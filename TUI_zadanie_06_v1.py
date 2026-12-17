# %% [markdown]
# # Zadanie 06 – Rozpoznávanie pohybovej aktivity
# Porovnáme logistickú regresiu a dve neurónové siete v PyTorch. Z 561 príznakov nameraných telefónom určujeme jednu zo šiestich aktivít. Identifikátor osoby slúži iba na rozdelenie dát.
#
# Spusti bunky zhora nadol. Pri prvom spustení sa stiahne [dataset UCI HAR](https://doi.org/10.24432/C54S4K) (Reyes-Ortiz a kol., 2013, CC BY 4.0).

# %%
import copy
import io
import json
import random
import zipfile
from pathlib import Path
from urllib.request import urlopen
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(2, torch.get_num_threads()))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
OUT = Path('vysledky_v1')
OUT.mkdir(exist_ok=True)
print('Zariadenie:', device, '| PyTorch:', torch.__version__)

# %% [markdown]
# ## 1. Načítanie dát
# Archív načítame priamo do pamäte a vyberieme iba číselné tabuľky.
# UCI môže poskytovať ZIP obsahujúci ďalší ZIP; podporujeme oba tvary.
# Prvé stiahnutie má približne 60 MB. Lokálna kópia sa pri opakovaní použije znova.

# %%
URL = 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'
archive = Path('uci_har_240.zip')
if not archive.exists():
    print('Sťahujem dataset...')
    with urlopen(URL, timeout=120) as response:
        contents = response.read()
    # Pred uložením overíme, že ide o ZIP.
    with zipfile.ZipFile(io.BytesIO(contents)) as check:
        assert check.namelist()
    temporary = archive.with_suffix('.part')
    temporary.write_bytes(contents)
    temporary.replace(archive)

def read_har_tables(path):
    with zipfile.ZipFile(path) as outer:
        nested = [n for n in outer.namelist() if n.endswith('UCI HAR Dataset.zip')]
        data = zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) if nested else outer
        def read(suffix, dtype=float):
            matches = [n for n in data.namelist() if n.endswith('/' + suffix) or n == suffix]
            assert len(matches) == 1, (suffix, matches)
            return np.loadtxt(io.BytesIO(data.read(matches[0])), dtype=dtype)
        result = (read('train/X_train.txt'), read('train/y_train.txt', int) - 1,
                  read('train/subject_train.txt', int), read('test/X_test.txt'),
                  read('test/y_test.txt', int) - 1, read('test/subject_test.txt', int))
        if nested:
            data.close()
        return result

X_original, y_original, persons_original, X_test, y_test, persons_test = read_har_tables(archive)
names = ['Chôdza', 'Schody nahor', 'Schody nadol', 'Sedenie', 'Státie', 'Ležanie']
assert X_original.shape[1] == X_test.shape[1] == 561
assert np.isfinite(X_original).all() and np.isfinite(X_test).all()
assert set(np.unique(y_original)) == set(range(6))
print('Oficiálny tréning:', X_original.shape, '| Oficiálny test:', X_test.shape)
print(pd.DataFrame({'Aktivita': names, 'Počet v pôvodnom tréningu': np.bincount(y_original)}))

# %% [markdown]
# ## 2. Tréning, validácia a test podľa osôb
# Zo zoznamu trénovacích osôb vyberieme päť celých osôb na validáciu.
# Výber je pevný vďaka seedu. Oficiálny test zostáva oddelený.
# Normalizácia: (x − priemer tréningu) / smerodajná odchýlka tréningu.

# %%
rng = np.random.default_rng(SEED)
val_people = np.sort(rng.choice(np.unique(persons_original), size=5, replace=False))
val_mask = np.isin(persons_original, val_people)
X_train, y_train = X_original[~val_mask], y_original[~val_mask]
X_val, y_val = X_original[val_mask], y_original[val_mask]
train_people = np.unique(persons_original[~val_mask])
assert not set(train_people) & set(val_people)
assert not set(persons_original) & set(persons_test)
for labels in (y_train, y_val, y_test):
    assert set(np.unique(labels)) == set(range(6))

mu = X_train.mean(axis=0)
sigma = np.maximum(X_train.std(axis=0), 1e-8)
X_train = ((X_train - mu) / sigma).astype('float32')
X_val = ((X_val - mu) / sigma).astype('float32')
X_test = ((X_test - mu) / sigma).astype('float32')
print('Trénovacie osoby:', train_people)
print('Validačné osoby:', val_people)
print('Testovacie osoby:', np.unique(persons_test))
counts = pd.DataFrame({'Tréning': np.bincount(y_train, minlength=6),
                       'Validácia': np.bincount(y_val, minlength=6),
                       'Test': np.bincount(y_test, minlength=6)}, index=names)
print(counts)
counts.plot.bar(figsize=(10, 4), rot=25)
plt.ylabel('Počet vzoriek')
plt.title('Zastúpenie aktivít v jednotlivých množinách')
plt.tight_layout()
plt.savefig(OUT / 'pocty_vzoriek.png', dpi=160)
plt.show()

# %%
def dataset(X, y):
    return TensorDataset(torch.from_numpy(X), torch.tensor(y, dtype=torch.long))

train_data = dataset(X_train, y_train)
val_data = dataset(X_val, y_val)
test_data = dataset(X_test, y_test)
BATCH_SIZE = 64
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

# %% [markdown]
# ## 3. Definícia modelov
# MLP: 561 vstupov → skrytá vrstva → ReLU → 6 výstupných logitov.
# Porovnáme 64 a 128 skrytých neurónov. Všetky ostatné nastavenia sú rovnaké.
# Logistická regresia má iba Linear(561, 6), bez skrytej vrstvy.
# CrossEntropyLoss interne spracuje logity; na výstup nedávame sigmoid ani softmax.

# %%
class ActivityModel(nn.Module):
    def __init__(self, input_size, hidden_neurons=None):
        super().__init__()
        if hidden_neurons is None:
            self.layers = nn.Linear(input_size, 6)
        else:
            self.layers = nn.Sequential(nn.Linear(input_size, hidden_neurons),
                                        nn.ReLU(), nn.Linear(hidden_neurons, 6))

    def forward(self, x):
        return self.layers(x)

criterion = nn.CrossEntropyLoss()

# %% [markdown]
# ## 4. Vyhodnocovanie a vlastná trénovacia slučka
# Jedna epocha = prechod všetkými trénovacími dávkami.
# zero_grad vymaže staré gradienty, backward vypočíta nové, step upraví váhy.
# Validácia váhy nemení. Najlepší stav vyberáme podľa validačnej straty.
# Skoré zastavenie ukončí učenie po 10 epochách bez zlepšenia.

# %%
def evaluate(model, loader):
    model.eval()
    total_loss, total = 0.0, 0
    actual, predicted = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * len(y)
            total += len(y)
            actual.extend(y.cpu().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
    return total_loss / total, np.array(actual), np.array(predicted)

MAX_EPOCHS = 60
PATIENCE = 10
LR = 0.001

def train_model(hidden_neurons):
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    model = ActivityModel(X_train.shape[1], hidden_neurons).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    history = []
    best_loss, stale, best_epoch = float('inf'), 0, 0
    best_state = None
    start = perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        val_loss, actual, predicted = evaluate(model, val_loader)
        val_acc = accuracy_score(actual, predicted)
        history.append({'epoch': epoch, 'train_loss': total_loss / len(train_data),
                        'val_loss': val_loss, 'val_accuracy': val_acc})
        print(f'Epocha {epoch:02d}: train={history[-1]["train_loss"]:.4f}, '
              f'val={val_loss:.4f}, val accuracy={val_acc:.2%}')
        if val_loss < best_loss - 1e-5:
            best_loss, stale, best_epoch = val_loss, 0, epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= PATIENCE:
            print('Skoré zastavenie.')
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch, perf_counter() - start

# %%
configurations = {'Logisticka_regresia': None, 'MLP_64': 64, 'MLP_128': 128}
models, histories, training_info = {}, {}, {}
for name, hidden in configurations.items():
    print('\nTrénujem:', name)
    model, history, best_epoch, seconds = train_model(hidden)
    models[name], histories[name] = model, history
    training_info[name] = {'Najlepšia epocha': best_epoch, 'Čas učenia [s]': seconds,
                           'Počet parametrov': sum(p.numel() for p in model.parameters())}
    history.to_csv(OUT / f'{name}_history.csv', index=False)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, history) in zip(axes, histories.items()):
    ax.plot(history.epoch, history.train_loss, label='Tréning')
    ax.plot(history.epoch, history.val_loss, label='Validácia')
    ax.axvline(training_info[name]['Najlepšia epocha'], linestyle=':', color='gray')
    ax.set(title=name, xlabel='Epocha', ylabel='Cross-entropy loss')
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / 'krivky_ucenia.png', dpi=160)
plt.show()

# %% [markdown]
# ## 5. Záverečný test
# Až teraz použijeme oficiálne testovacie osoby. Podľa testu už neladíme nastavenia.
# Accuracy je podiel správnych odpovedí. Macro F1 dáva každej aktivite rovnakú váhu.
# Riadky matice zámen = skutočná aktivita, stĺpce = predikovaná aktivita.

# %%
rows = []
fig, axes = plt.subplots(1, 3, figsize=(19, 5))
for ax, (name, model) in zip(axes, models.items()):
    test_loss, actual, predicted = evaluate(model, test_loader)
    rows.append({'Model': name, 'Accuracy': accuracy_score(actual, predicted),
                 'Macro F1': f1_score(actual, predicted, average='macro', zero_division=0),
                 'Test loss': test_loss, **training_info[name]})
    cm = confusion_matrix(actual, predicted, labels=range(6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=ax, cmap='Blues', colorbar=False, xticks_rotation=65)
    ax.set_title(name)
    ax.set_xlabel('Predikovaná aktivita')
    ax.set_ylabel('Skutočná aktivita')
    # Najčastejšie smerové zámeny (správnu diagonálu vynecháme).
    errors = [(int(cm[i, j]), names[i], names[j]) for i in range(6)
              for j in range(6) if i != j and cm[i, j] > 0]
    print('\n', name, '– najčastejšie zámeny:')
    for count, real, pred in sorted(errors, reverse=True)[:3]:
        print(f'  {real} → {pred}: {count} vzoriek')
    pd.DataFrame({'osoba': persons_test, 'skutocna_trieda': actual,
                  'predikovana_trieda': predicted}).to_csv(OUT / f'{name}_predikcie.csv', index=False)
    torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                'input_size': X_train.shape[1], 'hidden_neurons': configurations[name],
                'class_names': names}, OUT / f'{name}.pt')
plt.tight_layout()
plt.savefig(OUT / 'matice_zamen.png', dpi=160)
plt.show()
results = pd.DataFrame(rows)
print(results.to_string(index=False))
results.to_csv(OUT / 'porovnanie_modelov.csv', index=False)
np.savez(OUT / 'normalizacia.npz', mu=mu, sigma=sigma)
metadata = {'seed': SEED, 'train_people': train_people.tolist(),
            'val_people': val_people.tolist(), 'test_people': np.unique(persons_test).tolist(),
            'max_epochs': MAX_EPOCHS, 'patience': PATIENCE, 'lr': LR,
            'batch_size': BATCH_SIZE, 'torch': torch.__version__,
            'numpy': np.__version__, 'device': str(device), 'source': URL}
(OUT / 'nastavenia.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print('Výstupy sú uložené v:', OUT)

# %% [markdown]
# ## 6. Zhodnotenie výsledkov
# Pri zobrazenom behu na CPU so seedom 42 správne rozpoznala sieť so 64 skrytými neurónmi 2 760 z 2 947 testovacích vzoriek (93,65 %). Oproti logistickej regresii urobila o 18 chýb menej. Zdvojnásobenie počtu skrytých neurónov na 128 v tomto pokuse presnosť nezlepšilo.
#
# Pri sieti so 64 neurónmi tvorili zámeny sedenia a státia 95 zo 187 chýb. Pri oboch činnostiach sa telefón pohybuje málo, čo môže sťažiť ich rozlíšenie. Testovacie osoby sa nevyskytli pri učení ani validácii. Výsledky preto ukazujú, ako sa modelom darilo na ďalších ľuďoch v tomto konkrétnom rozdelení dát.
