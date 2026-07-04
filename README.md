# RecogNum

**Rozpoznávanie ručne kreslených číslic (0–9) a veľkých písmen (A–Z) pomocou
umelej neurónovej siete typu backpropagation.**

RecogNum je desktopová aplikácia pre Windows (C# / .NET WinForms), v ktorej
používateľ nakreslí znak do mriežky 10×10 aktívnych bodov a natrénovaná
neurónová sieť sa ho pokúsi rozpoznať. Sieť sa učí sama z tréningových vzorov
(backpropagation) a program zvláda aj neúplné či mierne skreslené vzory.

![Screenshot aplikácie RecogNum](docs/screenshot.png)

---

## Hlavné vlastnosti

- **Kreslenie znaku** do mriežky 10×10 – klikaním na bunky alebo ťahaním myšou.
- **Rozpoznávanie 36 tried** – číslice `0–9` a veľké tlačené písmená `A–Z`.
- **Neurónová sieť s backpropagation** trénovaná priamo v aplikácii na pozadí,
  bez blokovania používateľského rozhrania.
- **Odolnosť voči šumu** – vďaka augmentácii (posuny, náhodné preklopenie
  pixelov, výpadok aktívnych pixelov) sieť rozpozná aj neúplný ťah.
- **Zmysluplná istota + top-3 kandidáti** – výsledok sa vždy zobrazí spolu
  s tromi najpravdepodobnejšími znakmi a ich percentami.
- **Režim učenia (teach mode)** – používateľ môže sieť naučiť svoj vlastný
  štýl písania: nakreslí znak, vyberie, ktorý to je, a pridá ho ako vzor.
  Vlastné vzory sa **ukladajú na disk** a prežijú reštart programu.
- **Nastaviteľná miera zašumenia** tréningu posuvníkom (0–25 %).
- **Jeden zdrojový súbor** – celý projekt (UI, sieť, dáta) je v `Form1.cs`,
  UI sa vytvára v kóde, žiadny `*.Designer.cs` ani `*.resx`.

---

## Ako to funguje

### Architektúra siete

Dopredná neurónová sieť s jednou skrytou vrstvou:

| Vrstva      | Počet neurónov | Poznámka                                  |
| ----------- | -------------- | ----------------------------------------- |
| Vstupná     | 100            | mriežka 10×10, každý pixel 0/1            |
| Skrytá      | 80             | aktivácia sigmoida, s bias neurónom       |
| Výstupná    | 36             | 1 neurón na triedu (`0–9`, `A–Z`)         |

Bias je v oboch vrstvách realizovaný ako vstup navyše s konštantnou hodnotou 1.

### Tréning

- **Učenie:** backpropagation s momentom (gradientný zostup po chybovej ploche).
- **Tréningové dáta:** 36 zabudovaných šablón (10×10) + augmentácia:
  - posuny o 1 pixel (hore/dole/vľavo/vpravo),
  - náhodné preklopenie pixelov,
  - náhodný výpadok aktívnych pixelov (simuluje neúplný ťah),
  - plus prípadné **vlastné vzory** pridané používateľom.
- **Zastavovacie kritérium** sa vyhodnocuje deterministicky na čistých vzoroch
  (nie na zašumených), takže tréning spoľahlivo skončí – bežne za desiatky
  epôch, najneskôr po dosiahnutí tvrdého stropu.

Predvolené hyperparametre:

| Parameter                | Hodnota |
| ------------------------ | ------- |
| Rýchlosť učenia (η)      | 0.20    |
| Moment (α)               | 0.60    |
| Prah MSE (čisté vzory)   | 0.004   |
| Max. počet epôch         | 1000    |
| Miera zašumenia (default)| 10 %    |

### Rozpoznávanie

1. Nakreslený vzor sa **vycentruje** (bounding box sa posunie do stredu mriežky),
   takže nezáleží na presnej polohe kresby.
2. Prejde doprednou sieťou.
3. **Istota** sa počíta ako podiel víťazného výstupu na súčte všetkých výstupov –
   je to zmysluplnejšia miera než surová hodnota sigmoidy.
4. Zobrazí sa najlepší odhad a **traja najsilnejší kandidáti** s percentami.

---

## Režim učenia (naučenie vlastného štýlu)

Sieť má v základe len jednu šablónu na znak, takže najlepšie rozpozná znaky
kreslené podobne ako šablóna. Ak píšeš znak vlastným štýlom (napr. „A" s hrotom
hore namiesto plochého vrchu), môžeš sieť doučiť:

1. Nakresli znak do mriežky.
2. V rozbaľovacom zozname vyber, o ktorý znak ide.
3. Klikni na **„Naučiť nakreslený znak"** – vzor sa pridá a sieť sa hneď preučí.

Tlačidlo **„Zabudnúť vlastné"** vymaže všetky pridané vzory. Počet vlastných
vzorov zobrazuje riadok *„Vlastné vzory: N"*.

Vlastné vzory sa ukladajú do:

```
%LOCALAPPDATA%\RecogNum\user_samples.txt
```

Formát je jednoduchý textový – jeden riadok na vzor: `index_triedy:100 bitov`.

---

## Zostavenie a spustenie

### Požiadavky

- Windows
- .NET SDK (predvolene **.NET 10**; ak ho nemáš, v `RecogNum.csproj` zmeň
  `net10.0-windows` na `net8.0-windows` – LTS)

### Cez príkazový riadok

```bash
dotnet build -c Release
dotnet run -c Release
```

### Cez Visual Studio

Otvor `RecogNum.sln` a spusti projekt (F5).

---

## Štruktúra projektu

```
RecogNum/
├─ Form1.cs          # celý program: Program, Form1 (UI), BackpropNetwork, TrainingData
├─ RecogNum.csproj   # SDK-style projekt (WinForms)
├─ RecogNum.sln      # solution
├─ docs/
│  └─ screenshot.png # náhľad aplikácie
└─ README.md
```

Zdrojový kód je zámerne v jednom súbore `Form1.cs`, ktorý obsahuje:

- `Program` – vstupný bod aplikácie,
- `Form1` – celé používateľské rozhranie vytvárané v kóde,
- `BackpropNetwork` – neurónová sieť (dopredný výpočet + backpropagation),
- `TrainingData` – 36 tréningových šablón zapísaných čitateľne ako „ASCII-art".

---

## Ovládanie

| Prvok                     | Funkcia                                                  |
| ------------------------- | ------------------------------------------------------- |
| Mriežka 10×10             | kreslenie znaku (klik alebo ťah myšou)                  |
| **Rozpoznať**             | spustí rozpoznanie nakresleného znaku                   |
| **Vymazať**               | vyčistí mriežku                                         |
| **Pretrénovať sieť**      | znovu natrénuje sieť (napr. po zmene zašumenia)         |
| Rozbaľovací zoznam znakov | výber znaku pre „Zobraziť vzor" a „Naučiť"              |
| **Zobraziť vzor**         | zobrazí zabudovanú šablónu vybraného znaku              |
| **Naučiť nakreslený znak**| pridá aktuálnu kresbu ako vlastný vzor a preučí sieť    |
| **Zabudnúť vlastné**      | vymaže všetky vlastné vzory                             |
| **Zašumenie tréningu**    | posuvník miery augmentácie šumom (0–25 %)               |

---

## Obmedzenia

- Sieť sa učí z malého počtu šablón (jedna na znak), preto najspoľahlivejšie
  rozpozná znaky kreslené podobne ako vzor. Na vlastný rukopis použi režim
  učenia a pridaj si aj viac variantov toho istého znaku.
- Ak naučíš znak, ktorého tvar je pixelovo veľmi blízky inému znaku, sieť
  s pevnou kapacitou nemusí dokonale oddeliť úplne všetko; naučený znak sa
  však naučí vždy.
- Ide o názorný, vzdelávací projekt – nie o produkčný OCR systém.

---

## Poznámka k vývoju

Projekt bol refaktorovaný a rozšírený s asistenciou **Claude AI (Anthropic)** –
od opravy pôvodného algoritmu backpropagation, cez zrobustnenie rozpoznávania
neúplných vzorov, až po režim učenia vlastných znakov.
