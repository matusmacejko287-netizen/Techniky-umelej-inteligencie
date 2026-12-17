# Techniky umelej inteligencie

## Zadanie 06 – Rozpoznávanie pohybovej aktivity

Dokáže smartfón rozlíšiť sedenie od státia? V [skripte pre Python](TUI_zadanie_06_v1.py) porovnávame logistickú regresiu a dve neurónové siete v knižnici PyTorch. Modely pracujú s 561 príznakmi vypočítanými z meraní akcelerometra a gyroskopu. Každú vzorku zaradia do jednej zo šiestich tried – chôdza, chôdza hore schodmi, chôdza dole schodmi, sedenie, státie alebo ležanie.

## Spustenie vo Windows

Stiahni súbor [TUI_zadanie_06_v1.py](TUI_zadanie_06_v1.py) cez **Download raw file**. V jeho priečinku otvor PowerShell a spusti nasledujúce príkazy. Na testovanie sme použili Python 3.12 a CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch numpy pandas matplotlib scikit-learn
.\.venv\Scripts\python.exe TUI_zadanie_06_v1.py
```

Pri prvom spustení sa z UCI automaticky stiahne približne 60 MB dát. Ďalšie spustenia využijú uložený archív `uci_har_240.zip`. Ak sa otvorí okno s grafom, po prezretí ho zatvor, aby výpočet pokračoval.

Výsledky nájdeš v priečinku `vysledky_v1`. Súbor `porovnanie_modelov.csv` obsahuje výsledky všetkých troch modelov. Graf `krivky_ucenia.png` ukazuje priebeh tréningu a `matice_zamen.png` ukazuje, ktoré aktivity si modely zamieňali. Pri ďalšom spustení sa výsledky prepíšu.

## Ako sme modely porovnali

Zo 30 účastníkov sme 16 vyčlenili na tréning, 5 na validáciu a 9 na testovanie. Každý človek patrí iba do jednej skupiny. Modely tak testujeme na ľuďoch, ktorých údaje pri učení nevideli. Priemer a smerodajnú odchýlku na normalizáciu počítame iba z tréningových vzoriek.

Použili sme optimalizátor Adam s rýchlosťou učenia 0,001 a dávkami po 64 vzorkách. Tréning trvá najviac 60 epoch. Ak sa validačná strata 10 epoch po sebe nezlepší, tréning sa skončí skôr. Na testovanie použijeme váhy z epochy s najnižšou validačnou stratou.

## Výsledky na 2 947 testovacích vzorkách

| Model | Presnosť | Macro F1 | Počet chýb |
|---|---:|---:|---:|
| Logistická regresia | 93,04 % | 0,9307 | 205 |
| MLP so 64 skrytými neurónmi | **93,65 %** | **0,9363** | **187** |
| MLP so 128 skrytými neurónmi | 93,25 % | 0,9325 | 199 |

Najlepšie dopadla sieť so 64 skrytými neurónmi. Správne určila aktivitu v 2 760 prípadoch. Až 95 zo 187 chýb tvorili zámeny sedenia a státia. Pri oboch aktivitách sa telefón pohybuje málo, čo môže sťažiť ich rozlíšenie.

Výsledky platia pre tento experiment s hodnotou `SEED = 42`. Pri iných verziách knižníc alebo na inom zariadení sa môžu mierne líšiť.

## Zdroj dát

Reyes-Ortiz a kol. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository. Dáta sú dostupné pod licenciou [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
