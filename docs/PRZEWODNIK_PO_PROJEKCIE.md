# Przewodnik techniczny i architektoniczny po projekcie LUNKA

Niniejszy dokument stanowi kompletny, samowystarczalny podręcznik inżynierski oraz metodologiczny systemu **LUNKA** (*„Aplikacja wspomagająca analizę obrazów RTG klatki piersiowej z wykorzystaniem sieci neuronowych”*). Został opracowany tak, aby każda osoba zapoznająca się z projektem po raz pierwszy mogła prześledzić cały przepływ danych — od surowych obrazów ze zbioru CheXpert, przez trening i kalibrację modeli głębokiego uczenia, aż po bezstanowe API w FastAPI i interfejs negatoskopu PACS w Next.js — rozumiejąc zarówno przesłanki matematyczne i kliniczne, jak i dokładną lokalizację każdego mechanizmu w kodzie źródłowym.

Wszystkie przytaczane liczby, progi, kształty tensorów i ścieżki zostały zweryfikowane bezpośrednio wobec aktualnych plików i zamrożonych artefaktów w repozytorium.

---

## Spis treści

1. [Rozdział 1: Architektura całego systemu i decyzje projektowe](#rozdział-1-architektura-całego-systemu-i-decyzje-projektowe)
2. [Rozdział 2: Dane medyczne CheXpert, zapobieganie wyciekowi i preprocessing](#rozdział-2-dane-medyczne-chexpert-zapobieganie-wyciekowi-i-preprocessing)
3. [Rozdział 3: Architektury sieci neuronowych, trening i wyniki eksperymentów](#rozdział-3-architektury-sieci-neuronowych-trening-i-wyniki-eksperymentów)
4. [Rozdział 4: Kalibracja prawdopodobieństw i progi decyzyjne](#rozdział-4-kalibracja-prawdopodobieństw-i-progi-decyzyjne)
5. [Rozdział 5: Wyjaśnialność (XAI): Grad-CAM++, strefy anatomiczne i audyt wierności](#rozdział-5-wyjaśnialność-xai-grad-cam-strefy-anatomiczne-i-audyt-wierności)
6. [Rozdział 6: Architektura backendu i bezstanowy przepływ żądania](#rozdział-6-architektura-backendu-i-bezstanowy-przepływ-żądania)
7. [Rozdział 7: Architektura frontendu, decyzje UX i weryfikacja automatyczna](#rozdział-7-architektura-frontendu-decyzje-ux-i-weryfikacja-automatyczna)
8. [Rozdział 8: Najtrudniejsze pytania na obronę i gotowe odpowiedzi oparte na kodzie](#rozdział-8-najtrudniejsze-pytania-na-obronę-i-gotowe-odpowiedzi-oparte-na-kodzie)

---

## Rozdział 1: Architektura całego systemu i decyzje projektowe

### 1.1 Charakter problemu klinicznego: dlaczego klasyfikacja wieloetykietowa (*multi-label*)

**Intuicja i problem:** W klasycznym zadaniu rozpoznawania obrazów naturalnych (np. ImageNet) obiekt na zdjęciu należy do jednej wzajemnie wykluczającej się klasy (*multi-class*) — zdjęcie przedstawia kota albo psa, dlatego warstwa wyjściowa sieci stosuje funkcję `Softmax`, wymuszającą sumowanie się prawdopodobieństw do jedności ($\sum_c p_c = 1$). W radiologii klatki piersiowej założenie to jest błędne z definicji: u tego samego pacjenta bardzo często współwystępują jednocześnie dwie, trzy, a nawet cztery nieprawidłowości. Przykładowo niewydolność krążenia często objawia się naraz powiększeniem sylwetki serca (*Cardiomegaly*), obrzękiem płuc (*Edema*) oraz obustronnym płynem w jamach opłucnowych (*Pleural Effusion*), natomiast duży wysięk opłucnowy uciska sąsiedni miąższ płuca, wywołując niedodmę z ucisku (*Atelectasis*). Gdyby użyć warstwy `Softmax`, wysoka pewność dla wysięku opłucnowego matematycznie zaniżałaby prawdopodobieństwo współistniejącej niedodmy lub kardiomegalii.

**Jak to działa matematycznie i inżynieryjnie:** Model w systemie LUNKA traktuje każdą z 5 docelowych patologii ze zbioru CheXpert jako osobny, niezależny problem klasyfikacji binarnej, dzielący wspólny ekstraktor cech (*shared backbone*). Warstwa klasyfikująca emituje wektor 5 nieograniczonych logitów $\mathbf{z} = [z_0, z_1, z_2, z_3, z_4] \in \mathbb{R}^5$, bez operacji `Softmax` w poprzek klas. Funkcja straty liczy binarną entropię krzyżową niezależnie dla każdej z 5 składowych, co pozwala na dowolne współwystępowanie predykcji dodatnich (jak w próbce `04_multi_pathology.jpg`, gdzie wszystkie 5 klas przekracza próg) lub brak jakiejkolwiek klasy dodatniej dla zdjęcia prawidłowego (`05_normal_baseline.jpg`).

**Implementacja w repozytorium:** Zestaw 5 klas konkursowych jest zdefiniowany jako niezmienna krotka `TARGET_PATHOLOGIES` w [registry_specs.py](../ml/src/models/registry_specs.py#L8-L16):

| Indeks | Nazwa angielska (`TARGET_PATHOLOGIES`) | Nazwa polska w UI (`i18n.ts`) | Obraz radiologiczny i skala przestrzenna |
| :---: | :--- | :--- | :--- |
| `0` | `Atelectasis` | Niedodma | Pasmowate lub płatowe zapadnięcie miąższu ze wzrostem wysycenia |
| `1` | `Cardiomegaly` | Kardiomegalia | Globalne poszerzenie sylwetki serca względem szerokości klatki |
| `2` | `Consolidation` | Konsolidacja | Ogniskowe lub płatowe zacienienie pęcherzykowe zacierające naczynia |
| `3` | `Edema` | Obrzęk płuc | Rozlane, obustronne nacieki okołownękowe i linie Kerleya B |
| `4` | `Pleural Effusion` | Wysięk opłucnowy | Płyn w jamie opłucnej spłycający obwodowe kąty przeponowo-żebrowe |

Głowa klasyfikacyjna w [factory.py](../ml/src/models/factory.py#L89-L97) ustawia `num_classes=5` (`NUM_CLASSES`), a w czasie wnioskowania ([inference_service.py](../backend/app/services/inference_service.py#L101-L135)) każdy z 5 surowych logitów przechodzi osobno przez własną funkcję kalibracji Platta oraz porównywany jest z własnym progiem operacyjnym Youdena J.

### 1.2 Przepływ danych przez warstwy systemu

System składa się z dwóch niezależnych procesów komunikujących się lokalnie przez protokół HTTP/JSON (domyślnie backend FastAPI na porcie `8000`, frontend Next.js na porcie `3000`):

```text
+-----------------------------------------------------------------------------+
| PRZEGLADARKA (Next.js 16 / React 19 / TypeScript / Tailwind)                |
|  1. Start: rownolegle zapytania GET /api/v1/health i GET /api/v1/models      |
|  2. Uzytkownik wgrywa plik PNG/JPEG (<= 15 MB) lub zmienia model w naglowku |
|  3. Walidacja wstepna po stronie klienta (lib/samples.ts)                   |
|  4. Wyslanie POST /api/v1/analyze (multipart/form-data, explain_classes=all)|
+--------------------------------------+--------------------------------------+
                                       | HTTP (CORS + X-Medical-Disclaimer)
                                       v
+-----------------------------------------------------------------------------+
| BACKEND FASTAPI (backend/app/main.py -> api/v1/analyze.py)                  |
|  5. Middleware sprawdza Content-Length; MultiPartParser buforuje w RAM      |
|  6. image_validator.py: magic bytes PNG/JPEG, dekodowanie Pillow/EXIF, OOD  |
|  7. model_registry.py: pobranie asyncio.Lock dla modelu -> ThreadPool (2 w.)|
|  8. inference_service.py:                                                   |
|     - letterbox 512x512 do podgladu (display_preview_base64)                |
|     - letterbox 224x224 + ImageNet norm -> forward pass PyTorch (GPU/CPU)   |
|     - Platt scaling (a_c, b_c) + progi Youdena J -> 5 predykcji             |
|     - Grad-CAM++ dla wszystkich 5 klas -> 5x RGBA PNG 512x512 + 6+1 stref   |
|  9. description_service.py: deterministyczny raport tekstowy (zero LLM)      |
+--------------------------------------+--------------------------------------+
                                       | JSON (walidowany przez Zod w schemas.ts)
                                       v
+-----------------------------------------------------------------------------+
| STACJA PACS (RadiologyWorkspace.tsx + GradCamViewer.tsx + FindingsMatrix)   |
| 10. Renderowanie podgladu 512x512 oraz aktywnej nakladki RGBA               |
| 11. Natychmiastowe przelaczanie klas (1-5), krycia, mapy (H), stref (G)     |
| 12. Lokalizacja PL/EN bez ponownego wywolywania backendu (lib/i18n.ts)      |
+-----------------------------------------------------------------------------+
```

Kontrakt REST składa się z trzech punktów końcowych zgrupowanych w [router.py](../backend/app/api/v1/router.py):
- `GET /api/v1/health` ([health.py](../backend/app/api/v1/health.py)): zwraca status (`healthy` / `degraded`), wersję usługi (`1.0.0`), aktywne urządzenie (`cuda:0` lub `cpu`), nazwę GPU, listę załadowanych modeli i czas działania (`uptime_seconds`). Jeśli z jakiegoś powodu żaden checkpoint nie załadowałby się poprawnie, endpoint zgłasza status `"degraded"`, co nie blokuje aplikacji przed zwróceniem czytelnego błędu `503 MODEL_NOT_LOADED`.
- `GET /api/v1/models` ([models.py](../backend/app/api/v1/models.py)): zwraca metadane serwowanych modeli (`densenet121_chexpert` i `swin_tiny_chexpert`), ich wyniki Macro AUROC z `gold_test_valid` i `internal_test`, metodę kalibracji (`platt_scaling`), strategię progowania (`youden_j`) oraz obiekt `disclaimer`. Z tych danych nagłówek [ModelSelector.tsx](../frontend/src/components/ModelSelector.tsx) buduje etykiety `Swin-Tiny · 0.872` i `DenseNet-121 · 0.875` automatycznie po uruchomieniu.
- `POST /api/v1/analyze` ([analyze.py](../backend/app/api/v1/analyze.py)): przyjmuje plik obrazu oraz parametry analizy i zwraca pełny obiekt `AnalyzeResponse` z 5 predykcjami, mapami Grad-CAM++, strefami anatomicznymi, raportem tekstowym i telemetrią czasową poszczególnych etapów.

Podczas startu strony głównej [RadiologyWorkspace.tsx](../frontend/src/components/RadiologyWorkspace.tsx#L112-L130) wysyła równolegle `Promise.all([fetchHealth, fetchModels])` z timeoutem `5 s`. Gdy backend jeszcze wstaje (np. ładuje wagi na GPU), w górnej części ekranu widoczny jest nieblokujący pasek ładowania (`Ładowanie...` / `Loading...`), a interfejs zachowuje pełną responsywność. Jeśli połączenie nie powiedzie się, pojawia się czerwony pasek `backend-offline-banner` z przyciskiem `Ponów` (`Retry`) umożliwiającym natychmiastowe ponowienie połączenia bez odświeżania strony.

### 1.3 Środowisko lokalne i wymuszenie charakteru badawczo-edukacyjnego

**Intuicja i problem:** Projekty badawcze realizowane wyłącznie w notatnikach Jupyter lub Google Colab są trudne do zaprezentowania jako spójne narzędzie inżynierskie: sesje w chmurze wygasają, trudno w nich zapewnić równoległe bezpieczeństwo wątków przy użyciu haków Grad-CAM++, a przesyłanie obrazów na zewnętrzne serwery narusza zasady poufności danych medycznych (PHI — *Protected Health Information*). Ponadto systemy AI w medycynie niosą ryzyko tzw. *automation bias*, czyli bezkrytycznego traktowania wyniku modelu jako gotowego rozpoznania lekarskiego.

**Jak to działa inżynieryjnie:**
1. **Lokalny stos produkcyjny zamiast Colab:** Projekt opiera się na powtarzalnym środowisku lokalnym. Zależności Pythona `3.11` są przypięte w [pyproject.toml](../pyproject.toml) oraz [uv.lock](../uv.lock) wraz z indeksem `pytorch-cu128` dla akceleracji CUDA na RTX 3060. Warstwa frontendu jest kompilowana przez Next.js do samodzielnego pakietu serwerowego Node.js (`output: "standalone"` w [next.config.ts](../frontend/next.config.ts#L5)). Parametry uruchomienia (ścieżki wag, limit uploadu `15 MB`, timeout `30 s`, dozwolone pochodzenia CORS) definiuje klasa `Settings` w [config.py](../backend/app/core/config.py) oraz plik [.env.example](../.env.example). Do jednoklikowego uruchomienia na Windows służy [start_lunka.bat](../start_lunka.bat), a do uruchamiania kontenerowego [docker-compose.yml](../docker-compose.yml) i [docker-compose.gpu.yml](../docker-compose.gpu.yml) (z montowaniem katalogu `ml/artifacts/` jako wolumenu tylko do odczytu `:ro`).
2. **Przetwarzanie wyłącznie w ulotnej pamięci RAM:** Biblioteka Starlette (podstawa FastAPI) domyślnie zapisuje wgrane pliki większe niż `1 MiB` do plików tymczasowych na dysku (`MultiPartParser.spool_max_size`). W [main.py](../backend/app/main.py#L35-L40) limit ten jest celowo podnoszony przy starcie aplikacji:
   ```python
   formparsers.MultiPartParser.spool_max_size = (
       effective_settings.max_upload_bytes + 2 * 1024 * 1024
   )
   ```
   Przy limicie uploadu `15 MB` próg wynosi `17 MiB`, dzięki czemu żaden poprawny plik nie zostaje zrzucony na dysk. W [analyze.py](../backend/app/api/v1/analyze.py#L65-L93) strumień pliku czytany jest porcjami po `1 MiB` do listy `chunks` w RAM, składany w `raw_bytes`, dekodowany w pamięci i jawnie zwalniany (`del chunks`, `del raw_bytes`). W projekcie nie istnieje żadna baza danych ani zapis logów obrazowych.
3. **Warstwa ostrzeżeń regulacyjnych w API:** Middleware `safety_and_upload_middleware` ([main.py](../backend/app/main.py#L96-L99)) wstrzykuje do każdej odpowiedzi spod `/api/v1` nagłówek `X-Medical-Disclaimer: RESEARCH-AND-EDUCATIONAL-USE-ONLY`. Ten sam nagłówek oraz obiekt JSON `disclaimer` (`DISCLAIMER_PAYLOAD` z [constants.py](../backend/app/core/constants.py#L10-L18)) dołączane są do każdego komunikatu błędu w [errors.py](../backend/app/core/errors.py#L40-L62), a wygenerowany opis zawiera stałe pole `limitations_notice`.

---

## Rozdział 2: Dane medyczne CheXpert, zapobieganie wyciekowi i preprocessing

### 2.1 Budowa zbioru `CheXpert-v1.0-small` i odrzucenie projekcji bocznych (`Lateral`)

**Intuicja i problem:** Zbiór Stanford `CheXpert-v1.0-small` (~11,5 GB po rozpakowaniu) zawiera `223 414` radiogramów treningowych (`191 027` frontalnych i `32 387` bocznych) od `64 540` pacjentów oraz `234` oficjalne radiogramy walidacyjne (`202` frontalne od `200` pacjentów, ocenione konsensusem trzech certyfikowanych radiologów). Wersja `-small` ma krótszy bok przeskalowany do ~320 px (typowe wymiary `320×390` lub `390×320`), co pozwala utrzymać zbiór w buforze pamięci RAM systemu (32 GB RAM) i w pełni wykorzystać kartę RTX 3060 bez wąskiego gardła odczytu z dysku.

Dlaczego odrzucono `32 387` zdjęć bocznych (`Lateral`)? Na zdjęciu frontalnym (projekcje `AP` — przednio-tylna lub `PA` — tylno-przednia) prawe i lewe płuco rozdziela cień śródpiersia, a kąty przeponowo-żebrowe leżą symetrycznie przy bocznych krawędziach. Na zdjęciu bocznym oba płuca rzutują się na siebie wzajemnie, kręgosłup biegnie przy krawędzi grzbietowej, a serce przylega do mostka. Mieszanie obu geometrii w jednej sieci 2D zniekształcałoby filtry splotowe i uniemożliwiało przypisanie aktywacji Grad-CAM++ do lewego i prawego płuca.

**Implementacja w repozytorium:** W [chexpert_splits.py](../ml/src/datasets/chexpert_splits.py#L34-L46) funkcja `filter_frontal_views` filtruje ramkę danych warunkiem `df["Frontal/Lateral"].astype(str).str.strip() == "Frontal"`. Dodatkowo `verify_zero_patient_leakage` ([chexpert_splits.py](../ml/src/datasets/chexpert_splits.py#L129-L132)) weryfikuje każdy gotowy zbiór i rzuca `ValueError`, jeśli wykryje jakikolwiek widok inny niż `Frontal`.

### 2.2 Wyciek danych (*data leakage*) i stratyfikacja na poziomie pacjenta

**Intuicja i problem:** W szpitalnych bazach obrazowych pojedynczy pacjent ma często wiele zdjęć z kolejnych dni leczenia. Gdyby zbiór podzielono losowo na poziomie pojedynczych plików JPG, niemal identyczne obrazy tego samego pacjenta — z tą samą budową kostną, rozrusznikiem serca, cewnikami lub przewlekłą sylwetką serca — trafiłyby jednocześnie do zbioru uczącego i testowego. Model mógłby zapamiętywać cechy tożsamościowe pacjenta zamiast objawów choroby, sztucznie zawyżając AUROC.

**Jak to działa inżynieryjnie:** W skrypcie [prepare_splits.py](../ml/scripts/prepare_splits.py) i funkcji `create_patient_stratified_splits` ([chexpert_splits.py](../ml/src/datasets/chexpert_splits.py#L49-L113)):
1. Funkcja `extract_patient_id` wyciąga ze ścieżki pliku (np. `CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg`) identyfikator `patient00001` wyrażeniem regularnym `patient\d+`.
2. Profil pacjenta agreguje się poprzez `groupby("patient_id")`, sprawdzając binarnie, czy dana patologia wystąpiła u pacjenta w którymkolwiek badaniu (`(grp == 1.0).any(axis=0)`).
3. Na unikalnych pacjentach uruchamiana jest wieloetykietowa stratyfikacja grupowana `MultilabelStratifiedKFold(n_splits=10, shuffle=True, random_state=42)` z pakietu `iterative-stratification`:
   - **Fold 0** (10% pacjentów) -> `val_split.csv`
   - **Fold 1** (10% pacjentów) -> `internal_test_split.csv`
   - **Foldy 2–9** (80% pacjentów) -> `train_split.csv`
   - Oficjalny zbiór walidacyjny Stanforda (`valid.csv` po filtracji `Frontal`) -> `gold_test_valid.csv` (dodatkowo usuwa się z `train_frontal` ewentualnych pacjentów obecnych w `gold_test_valid`).
4. Aby uniemożliwić cichą modyfikację plików CSV, `save_splits_with_checksums` generuje manifest [split_checksums.sha256](../ml/data/splits/split_checksums.sha256), a `verify_split_checksums` weryfikuje zgodność sum SHA-256 wszystkich czterech plików.

**Konkretne liczby z repozytorium:** Zweryfikowane statystyki zamrożonych podziałów w `ml/data/splits/`:

| Plik podziału | Liczba obrazów (`Frontal`) | Unikalni pacjenci | Rola w potoku ML |
| :--- | :---: | :---: | :--- |
| `train_split.csv` | `152 968` | `51 627` | Aktualizacja wag sieci i estymacja `pos_weight` |
| `val_split.csv` | `18 739` | `6 453` | Early stopping, dopasowanie Platta i progów Youdena J |
| `internal_test_split.csv` | `19 320` | `6 454` | Główny test statystyczny (DeLong, ECE, bootstrap CI) |
| `gold_test_valid.csv` | `202` | `200` | Niezależny benchmark kliniczny (konsensus 3 radiologów) |

Przecięcie zbiorów `patient_id` między każdą parą tych 4 partycji jest zbiorem pustym ($\emptyset$), czego pilnują testy w [test_splits_no_leakage.py](../tests/ml/test_splits_no_leakage.py).

### 2.3 Potok transformacji obrazu i zakazane augmentacje

**Intuicja i problem:** W klasyfikacji obrazów naturalnych standardem jest użycie `RandomResizedCrop` i `HorizontalFlip`. Na radiogramach klatki piersiowej zabiegi te niszczą sens anatomiczny i fizykę obrazowania:
- **`HorizontalFlip` (odbicie poziome):** U >99,98% ludzi serce leży po lewej stronie (lewokardia). Odbicie lewo–prawo generuje sztuczną dekstrokardię, psuje priory `Cardiomegaly` i odwraca strony prawą/lewą w strefach Grad-CAM++.
- **`VerticalFlip` (odbicie pionowe):** Płyn w jamie opłucnej opada zgodnie z grawitacją do podstawy płuc; odwrócenie pionowe przenosi go w szczyty płuc, co jest fizycznie niemożliwe.
- **`RandomResizedCrop` (agresywne przycinanie):** Zdjęcia CheXpert są prostokątne (`320×390`, `390×320`). Przycięcie brzegów obcina boczne kąty przeponowo-żebrowe (kluczowe dla `Pleural Effusion`) oraz boczne ściany żeber (niezbędne do oceny powiększenia sylwetki serca w `Cardiomegaly`). Etykieta obrazu pozostałaby pozytywna mimo usunięcia samej zmiany z kadru.

**Implementacja w repozytorium:** W [transforms.py](../ml/src/datasets/transforms.py#L19-L86) stała `FORBIDDEN_AUGMENTATION_TYPES` wymienia `VerticalFlip`, `HorizontalFlip`, `RandomRotate90`, `Transpose`, `RandomResizedCrop`, `ColorJitter` i `InvertImg` (egzekwowane w [test_transforms_and_labels.py](../tests/ml/test_transforms_and_labels.py)). Zamiast przycinania potoki `build_train_transforms` i `build_eval_transforms` wykonują kolejno:

```text
Przyklad A: obraz pionowy (320 x 390)       Przyklad B: obraz poziomy (390 x 320)
  LongestMaxSize(224) -> 184 x 224          LongestMaxSize(224) -> 224 x 184
  PadIfNeeded(224,224) -> [czarne boki]     PadIfNeeded(224,224) -> [czarna gora/dol]

  +----+---------------+----+               +-----------------------+
  |    |               |    |               |   czarne dopelnienie  |
  |  0 |   klatka      |  0 |               +-----------------------+
  |  0 |  piersiowa    |  0 |               |   klatka piersiowa    |
  |    |   184 x 224   |    |               |       224 x 184       |
  |    |               |    |               +-----------------------+
  +----+---------------+----+               |   czarne dopelnienie  |
  <---------- 224 ---------->               +-----------------------+
```

1. `A.LongestMaxSize(max_size=224, interpolation=cv2.INTER_AREA)` — proporcjonalne przeskalowanie dłuższego boku do `224 px`.
2. `A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, fill=0)` — dopełnienie krótszego boku czernią (`0`) do kwadratu `224×224`, zachowując cały kontur klatki piersiowej.
3. W treningu dodawane są wyłącznie łagodne perturbacje: `A.Affine(scale=(0.92, 1.08), translate_percent=(-0.05, 0.05), rotate=(-10.0, 10.0), fill=0, p=0.7)`, `A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5)` oraz `A.GaussNoise(std_range=(0.01, 0.03), p=0.25)`.
4. Jednokanałowy obraz `uint8` jest powielany do 3 kanałów `[H, W, 3]` (`load_grayscale_as_rgb`) i normalizowany statystykami ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`), dając tensor `float32` `[3, 224, 224]`.

Dla modeli referencyjnych `TorchXRayVision` klasa `CheXpertDataset` ([chexpert_dataset.py](../ml/src/datasets/chexpert_dataset.py#L170-L173)) wybiera gałąź `model_mode="xrv"` i wywołuje `preprocess_for_xrv` ([transforms.py](../ml/src/datasets/transforms.py#L97-L115)): skaluje jasności przez `xrv.datasets.normalize(..., maxval=255.0)` do przedziału **`[-1024, 1024]`**, wykonuje `XRayCenterCrop()` i `XRayResizer(224)`, zwracając tensor `[1, 224, 224]`. Wyrównanie histogramu CLAHE pozostaje wyłączone (`use_clahe: false` w YAML), aby lokalne podbijanie kontrastu nie maskowało rozlanych zmian w `Edema` i `Consolidation`.

### 2.4 Niepewne etykiety (`-1`) i niezbalansowanie klas (`pos_weight`)

**Intuicja i problem:** Etykiety CheXpert pochodzą z analizy opisów radiologicznych przez parser NLP. Poza jednoznacznymi `1.0` i `0.0` (oraz brakiem wzmianki `NaN` -> `0.0`), w danych treningowych występuje etykieta `-1.0` oznaczająca niepewność (*„możliwy obrzęk”*, *„nie można wykluczyć konsolidacji”*). Równocześnie klasy są silnie niezbalansowane — na `internal_test_split.csv` udział etykiet pozytywnych wynosi:
- `Consolidation`: `1278 / 16 884` (**`7,57%`**)
- `Cardiomegaly`: `2407 / 18 659` (**`12,90%`**)
- `Atelectasis`: `2997 / 16 248` (**`18,45%`**)
- `Edema`: `4918 / 18 121` (**`27,14%`**)
- `Pleural Effusion`: `7869 / 18 340` (**`42,91%`**)

**Jak to działa matematycznie i inżynieryjnie:**
1. **Polityka niepewności `class_specific_lsr`:** W [chexpert_dataset.py](../ml/src/datasets/chexpert_dataset.py#L30-L85) podczas treningu (`is_eval=False`) etykiety `-1` mapowane są zgodnie z charakterystyką kliniczną (Irvin et al., AAAI 2019 + *Label Smoothing Regularization*):
   - `Atelectasis`, `Edema`, `Pleural Effusion`: `-1` -> **`0.80`** (`U-Ones + LSR`), bo określenia niepewne zwykle odpowiadają drobnym, wczesnym zmianom.
   - `Cardiomegaly`, `Consolidation`: `-1` -> **`0.15`** (`U-Zeros + LSR`), bo wątpliwości typu *„niedodma vs konsolidacja”* lub poszerzenie sylwetki na zdjęciu AP częściej nie oznaczają jednoznacznej konsolidacji ani kardiomegalii.
   - W trybie ewaluacji (`is_eval=True`) wszystkie wpisy `-1` otrzymują `mask = 0.0`, więc walidacja i testy oceniają model wyłącznie na jednoznacznych etykietach `0` i `1`.
2. **Ważona funkcja straty `MaskedBCEWithLogitsLoss`:** W [losses.py](../ml/src/training/losses.py) strata mnożona jest elementowo przez maskę `mask` i dzielona przez `mask_f.sum().clamp_min(1.0)`. Wagi `pos_weight` wylicza `compute_pos_weights` ([chexpert_dataset.py](../ml/src/datasets/chexpert_dataset.py#L87-L101)) wyłącznie z `train_split.csv`:
   $$\text{pos\_weight}[c] = \text{clamp}\left(\frac{N_{\text{neg}}[c]}{\max(N_{\text{pos}}[c], 1)},\; 1.0,\; 10.0\right)$$
   Przycięcie górne `10.0` (parametr `pos_weight_max` w YAML) chroni przed skokami gradientu dla rzadkiej klasy `Consolidation` (gdzie $N_{\text{neg}}/N_{\text{pos}} \approx 12.2$), wymuszając wysoką czułość przy jednoczesnej stabilności uczenia.

---

## Rozdział 3: Architektury sieci neuronowych, trening i wyniki eksperymentów

### 3.1 Dwa paradygmaty wizji komputerowej: `DenseNet-121` (CNN) vs `Swin-Tiny` (ViT)

W fabryce modeli [factory.py](../ml/src/models/factory.py) oraz rejestrze [registry_specs.py](../ml/src/models/registry_specs.py) zestawiono dwie odmienne architektury:

#### `DenseNet-121` (`densenet121_chexpert`)
- **Konstrukcja:** Konwolucyjna sieć neuronowa (`timm`: `densenet121.ra_in1k`, ~7,98M parametrów). Składa się z 4 gęstych bloków (*dense blocks*), w których każda kolejna warstwa otrzymuje jako wejście konkatenację map cech ze wszystkich poprzednich warstw danego bloku.
- **Induktywne uprzedzenie (*inductive bias*):** Lokalne filtry `3×3` i `1×1` z bezpośrednim przepływem cech niskopoziomowych do warstw głębokich sprzyjają wykrywaniu ostrych krawędzi, linii niedodmy oraz drobnej tekstury zagęszczeń miąższowych.
- **Przepływ tensorów:** Wejście `[B, 3, 224, 224]` -> ostatnia warstwa gęstego bloku `denseblock4.denselayer16` o kształcie `[B, 1024, 7, 7]` -> globalne uśrednianie -> wektor `1024` -> głowa `Dropout(0.2) -> Linear(1024, 5)` -> logity `[B, 5]`.

#### `Swin-Tiny` (`swin_tiny_chexpert`)
- **Konstrukcja:** Hierarchiczny Vision Transformer (`timm`: `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`, ~28,3M parametrów, pretrenowany na ImageNet-22K i dostrojony na ImageNet-1K). W odróżnieniu od zwykłego `ViT-Base` (grube łaty `16×16`), Swin zaczyna od drobnych łat `4×4` (`56×56` tokenów) i łączy je hierarchicznie w 4 etapach aż do siatki `7×7` o 768 kanałach (`[B, 7, 7, 768]` w formacie `BHWC` w `timm >= 1.0`).
- **Induktywne uprzedzenie:** Mechanizm *shifted-window self-attention* oblicza samouwagę w oknach `7×7` przesuwanych między kolejnymi blokami. Pozwala to łączyć informacje z odległych stref klatki piersiowej — porównywać szerokość sylwetki serca z szerokością obu żeber (`Cardiomegaly`) czy analizować symetrię obustronnych nacieków (`Edema`).

### 3.2 Dwuetapowy schemat treningu, AMP `bfloat16` i powtarzalność

Powtarzalność zapewnia [reproducibility.py](../ml/src/utils/reproducibility.py) (`seed_everything(42)` blokujące RNG Pythona, NumPy, PyTorch, CUDA oraz ustawiające `cudnn.deterministic = True`). Sam trening prowadzi `Trainer` ([trainer.py](../ml/src/training/trainer.py)) według plików [densenet121_chexpert.yaml](../ml/configs/densenet121_chexpert.yaml) oraz [swin_tiny_chexpert.yaml](../ml/configs/swin_tiny_chexpert.yaml), uruchamianych przez [train.py](../ml/scripts/train.py):

1. **Etap 1 — rozgrzewka głowy (epoka 1):** `set_backbone_trainable(model, False)` zamraża szkielet. Trenuje wyłącznie warstwa klasyfikacyjna (`AdamW`, `lr = 1e-3`), aby duże gradienty losowo zainicjowanej głowy nie uszkodziły pretrenowanych wag.
2. **Etap 2 — pełne dostrajanie (epoki 2–12):** `set_backbone_trainable(model, True)` odblokowuje wszystkie warstwy z dwiema stopami uczenia (`build_discriminative_param_groups`):
   - `DenseNet-121`: `lr_backbone = 1e-4`, `lr_head = 5e-4`, `weight_decay = 0.01`, `batch_size = 64`, `grad_accum_steps = 1`.
   - `Swin-Tiny`: `lr_backbone = 5e-5`, `lr_head = 3e-4`, `weight_decay = 0.05`, `drop_path_rate = 0.2`, `batch_size = 32`, `grad_accum_steps = 2`.
   - Wspólne ustawienia: **efektywny batch = 64**, `CosineAnnealingLR` (`min_lr = 1e-6`) z 5% rozgrzewką liniową, przycinanie gradientów `max_grad_norm = 1.0`, `early_stopping_patience = 4` na `val_macro_auroc`, `num_workers = 4` (profil Windows `spawn` z `pin_memory = True`, `persistent_workers = True`, `prefetch_factor = 2`), mieszana precyzja `torch.bfloat16` (natywna dla RTX 3060 Ampere `sm_86`, bez potrzeby `GradScaler`) oraz logowanie do lokalnego MLflow (`sqlite:///ml/mlruns/mlflow.db`).

**Jak działa akumulacja gradientów i harmonogram kosinusowy w `_run_train_epoch` ([trainer.py](../ml/src/training/trainer.py#L136-L294)):**  
Aby rzetelnie porównać architekturę `Swin-Tiny` (wymagającą większej pamięci na mapy aktywacji uwagi przy `batch_size = 64`) z `DenseNet-121`, dla `Swin-Tiny` zastosowano `batch_size = 32` i `grad_accum_steps = 2`. W pętli treningowej każda mikro-partia ma dzieloną stratę przez `accum = 2` (`loss = criterion(...) / float(accum)`), a `loss.backward()` sumuje gradienty w buforach `.grad`. Dopiero co drugi krok (`(batch_idx + 1) % accum == 0`) wykonywane jest przycięcie normy gradientu (`clip_grad_norm_`), krok optymalizatora `optimizer.step()`, wyzerowanie gradientów (`zero_grad(set_to_none=True)`) i krok harmonogramu `scheduler.step()`. Harmonogram `_build_cosine_warmup_lambda` liniowo podnosi stopę uczenia przez pierwsze 5% kroków etapu 2 (chroniąc przed skokiem momentu w AdamW tuż po odmrożeniu szkieletu), a następnie łagodnie wygasza ją po krzywej kosinusowej do `min_lr = 1e-6`.

Zarejestrowane przebiegi z [densenet121_chexpert/training_summary.json](../ml/artifacts/checkpoints/densenet121_chexpert/training_summary.json) oraz [swin_tiny_chexpert/training_summary.json](../ml/artifacts/checkpoints/swin_tiny_chexpert/training_summary.json):

| Epoka (Etap) | `densenet121_chexpert` Val Macro AUROC | `densenet121_chexpert` Czas / VRAM | `swin_tiny_chexpert` Val Macro AUROC | `swin_tiny_chexpert` Czas / VRAM |
| :---: | :---: | :---: | :---: | :---: |
| Ep. 1 (Etap 1) | `0.6961` | `438,1 s` / `387,3 MB` | `0.6932` | `360,3 s` / `521,3 MB` |
| Ep. 2 (Etap 2) | `0.7974` | `600,2 s` / `4225,8 MB` | `0.7960` | `716,5 s` / `2679,0 MB` |
| Ep. 5 (Etap 2) | **`0.8129`** *(best.pt)* | `591,1 s` / `4225,8 MB` | `0.8115` | `680,0 s` / `2679,0 MB` |
| Ep. 9 (Etap 2) | `0.8018` *(early stop)* | `620,9 s` / `4225,8 MB` | `0.8176` | `679,7 s` / `2679,0 MB` |
| Ep. 12 (Etap 2) | — | — | **`0.8178`** *(best.pt)* | `679,2 s` / `2679,0 MB` |

`DenseNet-121` osiągnął maksimum szybciej (epoka 5), po czym zaczął lekko przeuczać (early stopping po ep. 9), natomiast `Swin-Tiny` dzięki niższej stopie uczenia (`5e-5`) i `drop_path_rate = 0.2` poprawiał wynik walidacyjny aż do epoki 12.

### 3.3 Benchmark na `internal_test` i `gold_test_valid`, test DeLonga i rola `TorchXRayVision` (`XRV Ref`)

Skrypt [evaluate_benchmark.py](../ml/scripts/evaluate_benchmark.py) według konfiguracji [eval_benchmark.yaml](../ml/configs/eval_benchmark.yaml) przeprowadza ewaluację z **1000-krotnym bootstrapem klastrowanym po pacjencie**, **dwustronnym testem DeLonga** oraz generuje 7 wykresów ROC, PR i niezawodności kalibracji w `docs/figures/` ([plots.py](../ml/src/evaluation/plots.py)).

**Dlaczego bootstrap klastrowany po pacjencie i test DeLonga ([metrics.py](../ml/src/evaluation/metrics.py#L23-L185)):**
- **Bootstrap po pacjencie (`patient_clustered_bootstrap_ci`):** Na `internal_test_split.csv` przypada średnio ~3 badania na pacjenta (`19 320 / 6 454`). Zwykłe losowanie wierszy z powtórzeniami zakładałoby niezależność obserwacji i sztucznie zawężało przedziały ufności 95% CI. Funkcja grupuje indeksy wierszy po unikalnym `patient_id` i w każdej z `1000` iteracji losuje ze zwracaniem całych pacjentów (`rng.integers(0, n_patients, size=n_patients)`), zachowując korelację wewnątrzpacjencką.
- **Sparowany test DeLonga (`delong_roc_test`):** Ponieważ porównujemy dwa modele (`Swin-Tiny` i `DenseNet-121`) na dokładnie tych samych zdjęciach, ich wskaźniki AUROC są statystycznie skorelowane. Zamiast naiwnego porównania przedziałów ufności, metoda DeLonga wylicza składowe strukturalne rankowania ($V_{10}$ dla przypadków dodatnich i $V_{01}$ dla ujemnych), macierze kowariancji $S_X$ i $S_Y$ obu modeli oraz wariancję różnicy $\text{Var}(\text{AUC}_A - \text{AUC}_B) = (\text{cov}_{00} + \text{cov}_{11} - 2 \cdot \text{cov}_{01})$, wyznaczając dokładną statystykę $Z$ i dwustronne $p$-value z rozkładu normalnego. Na `internal_test` ($N \approx 19\text{ tys.}$) test ma pełną moc do wykrycia nawet drobnych różnic rzędu `0.005` AUROC; na `gold_test_valid` ($N = 202$) moc jest ograniczona, dlatego wartości $p$ na tym drugim zbiorze raportowane są pomocniczo.

**Adapter referencyjny `XRVLogitAdapter` ([factory.py](../ml/src/models/factory.py#L22-L73)):**  
Publiczne modele `torchxrayvision` (`xrv_densenet121_chex` trenowany na `train.csv` CheXpert oraz `xrv_densenet121_mimic` trenowany na MIMIC-CXR) zwracają 18-klasowe wektory, w których `"Pleural Effusion"` nazywa się `"Effusion"`, a domyślnie włączona funkcja `op_norm` przeskalowuje wyjścia wokół progu operacyjnego `0.5`. Adapter mapuje dynamicznie 5 docelowych indeksów, zapisuje oryginalne progi `native_op_threshs` w buforze i twardo ustawia `op_threshs = None` oraz `apply_sigmoid = False`, dzięki czemu zwraca czyste surowe logity identyczne jak modele `timm`.

Ponieważ `xrv_densenet121_chex` był trenowany na całym `train.csv` Stanforda, mógł widzieć pacjentów z `val_split` i `internal_test_split`. Dlatego w [eval_benchmark.yaml](../ml/configs/eval_benchmark.yaml#L24-L27) ewaluuje się go **wyłącznie na nietkniętym `gold_test_valid.csv`**, a aplikacja webowa ([config.py](../backend/app/core/config.py#L35-L39), [model_registry.py](../backend/app/services/model_registry.py#L110-L113)) serwuje **tylko dwa własne skalibrowane modele** (`swin_tiny_chexpert` i `densenet121_chexpert`).

Wyniki szczegółowe z [benchmark_results.json](../ml/artifacts/benchmark_results.json) oraz [thesis_results_summary.md](thesis_results_summary.md):

#### A. Zbiór wewnętrzny `internal_test_split.csv` ($16\,248\text{–}18\,659$ etykietowanych obrazów na klasę)

| Model | Patologia | Próg | AUROC [95% CI] | PR-AUC | F1 | Czułość | Swoistość |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | Atelectasis | `0.1946` | `0.7276` `[0.7165, 0.7383]` | `0.3648` | `0.4153` | `0.7411` | `0.5865` |
| `swin_tiny_chexpert` | Cardiomegaly | `0.1399` | `0.8777` `[0.8663, 0.8874]` | `0.5910` | `0.5214` | `0.8006` | `0.8118` |
| `swin_tiny_chexpert` | Consolidation | `0.0712` | `0.7538` `[0.7385, 0.7682]` | `0.2074` | `0.2325` | `0.7739` | `0.6001` |
| `swin_tiny_chexpert` | Edema | `0.2988` | `0.8613` `[0.8537, 0.8684]` | `0.6867` | `0.6574` | `0.7961` | `0.7669` |
| `swin_tiny_chexpert` | Pleural Effusion | `0.4305` | `0.8940` `[0.8882, 0.9001]` | `0.8561` | `0.7906` | `0.8349` | `0.7917` |
| `densenet121_chexpert` | Atelectasis | `0.1969` | `0.7178` `[0.7065, 0.7291]` | `0.3466` | `0.4071` | `0.7267` | `0.5830` |
| `densenet121_chexpert` | Cardiomegaly | `0.1252` | `0.8733` `[0.8618, 0.8832]` | `0.5867` | `0.5066` | `0.8122` | `0.7935` |
| `densenet121_chexpert` | Consolidation | `0.0790` | `0.7498` `[0.7345, 0.7640]` | `0.1930` | `0.2354` | `0.7441` | `0.6251` |
| `densenet121_chexpert` | Edema | `0.2429` | `0.8524` `[0.8445, 0.8601]` | `0.6737` | `0.6380` | `0.8349` | `0.7086` |
| `densenet121_chexpert` | Pleural Effusion | `0.3855` | `0.8933` `[0.8876, 0.8991]` | `0.8547` | `0.7923` | `0.8555` | `0.7716` |
| **Makro (`Swin-Tiny`)** | — | — | **`0.8229`** `[0.8177, 0.8276]` | **`0.5412`** | **`0.5234`** | `0.7893` | **`0.7114`** |
| **Makro (`DenseNet-121`)** | — | — | `0.8173` `[0.8122, 0.8219]` | `0.5309` | `0.5159` | **`0.7947`** | `0.6963` |
| **Makro (`XRV MIMIC`)** | — | — | `0.6680` `[0.6612, 0.6745]` | `0.3233` | `0.3983` | `0.7671` | `0.4893` |

W teście DeLonga na `internal_test` `swin_tiny_chexpert` przewyższa `densenet121_chexpert` istotnie statystycznie w `Edema` ($\Delta = +0.0089$, $Z = +6.54$, $p = 5.99 \times 10^{-11}$), `Atelectasis` ($\Delta = +0.0098$, $Z = +3.70$, $p = 2.19 \times 10^{-4}$) i `Cardiomegaly` ($\Delta = +0.0044$, $Z = +2.36$, $p = 0.0184$), a w `Consolidation` ($p = 0.2862$) i `Pleural Effusion` ($p = 0.4262$) różnice są nieistotne statystycznie.

#### B. Zbiór ekspercki `gold_test_valid.csv` ($N = 202$, konsensus 3 radiologów)

| Model | Patologia (`Pos / 202`) | AUROC [95% CI] | PR-AUC | F1 | Czułość | Swoistość |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | Atelectasis (`75`) | `0.8136` `[0.7513, 0.8695]` | `0.6604` | `0.6946` | `0.7733` | `0.7323` |
| `swin_tiny_chexpert` | Cardiomegaly (`66`) | `0.7807` `[0.7057, 0.8484]` | `0.7113` | `0.5600` | `0.4242` | `0.9559` |
| `swin_tiny_chexpert` | Consolidation (`32`) | `0.9062` `[0.8619, 0.9433]` | `0.6413` | `0.5769` | `0.9375` | `0.7529` |
| `swin_tiny_chexpert` | Edema (`42`) | `0.9307` `[0.8919, 0.9639]` | `0.7554` | `0.7525` | `0.9048` | `0.8688` |
| `swin_tiny_chexpert` | Pleural Effusion (`64`) | `0.9307` `[0.8942, 0.9600]` | `0.8733` | `0.7846` | `0.7969` | `0.8913` |
| `densenet121_chexpert` | Atelectasis (`75`) | `0.8062` `[0.7444, 0.8615]` | `0.6605` | `0.6941` | `0.7867` | `0.7165` |
| `densenet121_chexpert` | Cardiomegaly (`66`) | `0.7772` `[0.6970, 0.8497]` | `0.7168` | `0.6552` | `0.5758` | `0.9118` |
| `densenet121_chexpert` | Consolidation (`32`) | `0.9270` `[0.8829, 0.9612]` | `0.6942` | `0.6458` | `0.9688` | `0.8059` |
| `densenet121_chexpert` | Edema (`42`) | `0.9305` `[0.8924, 0.9634]` | `0.7529` | `0.7059` | `0.8571` | `0.8500` |
| `densenet121_chexpert` | Pleural Effusion (`64`) | `0.9341` `[0.8961, 0.9626]` | `0.8892` | `0.7970` | `0.8281` | `0.8841` |
| **Makro (`DenseNet-121`)** | — | **`0.8750`** `[0.8466, 0.8977]` | **`0.7427`** | **`0.6996`** | `0.8033` | `0.8336` |
| **Makro (`Swin-Tiny`)** | — | `0.8724` `[0.8448, 0.8948]` | `0.7284` | `0.6737` | `0.7673` | **`0.8402`** |
| **Makro (`XRV CheXpert Ref`)** | *(Raw Sigmoid + native `op_threshs`)* | `0.8283` `[0.7964, 0.8580]` | `0.6307` | `0.5336` | `0.9668` | `0.3972` |
| **Makro (`XRV MIMIC Zero-Shot`)** | *(Platt + Youden J)* | `0.7558` `[0.7173, 0.7950]` | `0.4843` | `0.5529` | `0.7394` | `0.6686` |

Warto zauważyć, że przy `N = 202` oba nasze modele osiągają na `Consolidation`, `Edema` i `Pleural Effusion` AUROC rzędu `0.906–0.934` oraz wyraźnie wyprzedzają `XRV CheXpert Ref` (zwłaszcza w `Edema` i `Pleural Effusion`, gdzie przewaga ~`+0.10` AUROC ma $p < 0.001$ w teście DeLonga, a swoistość XRV przy jego natywnych progach spada do `0.3972`).

---

## Rozdział 4: Kalibracja prawdopodobieństw i progi decyzyjne

### 4.1 Dlaczego surowe logity i próg `50%` nie działają

**Intuicja i problem:** W trakcie treningu użyliśmy wag `pos_weight > 1` w funkcji `BCEWithLogitsLoss`. Matematycznie pomnożenie składnika pozytywnego przez $w > 1$ przesuwa równowagę surowego logitu $z$ w górę o $\ln(w)$:
$$z_{\text{ważony}} \approx \text{logit}(p_{\text{prawdziwe}}) + \ln(\text{pos\_weight})$$
Jeśli bezpośrednio na taki logit nałożymy standardową funkcję sigmoidalną $\sigma(z) = \frac{1}{1 + e^{-z}}$, sieć będzie systematycznie zawyżać oceniane prawdopodobieństwo choroby (np. dla rzadkiej klasy o rzeczywistym ryzyku $4\%$ zwróci $27\%$). Z drugiej strony przyjęcie uniwersalnego progu `50%` dla wszystkich 5 klas sprawiłoby, że dla rzadkich patologii (np. `Consolidation` o częstości ~`7,6%`) niemal żaden przypadek dodatni nie przekroczyłby progu odcięcia.

### 4.2 Matematyka kalibracji Platta i strażnik `FORBIDDEN_VAL_CALIBRATION_MODELS`

**Jak to działa matematycznie:** Kalibracja Platta dopasowuje *post-hoc* na zbiorze walidacyjnym (`val_split.csv`) osobną jednowymiarową regresję logistyczną dla każdej klasy $c$, przyjmując jako cechę wejściową jej surowy logit $z_c$:
$$P_{\text{cal}}(y_c = 1 \mid z_c) = \sigma(a_c \cdot z_c + b_c) = \frac{1}{1 + \exp(-(a_c \cdot z_c + b_c))}$$

W funkcji `fit_platt_scaling` ([calibration.py](../ml/src/evaluation/calibration.py#L30-L71)) parametry $(a_c, b_c)$ minimalizują ujemną log-wiarygodność (BCE NLL) algorytmem `L-BFGS-B` (`scipy.optimize.minimize(..., bounds=[(1e-4, None), (None, None)])`):
$$\mathcal{L}(a_c, b_c) = \frac{1}{N}\sum_{i=1}^N \left[\ln(1 + e^{a_c z_{i,c} + b_c}) - y_{i,c}(a_c z_{i,c} + b_c)\right]$$
Ograniczenie $a_c \ge 10^{-4}$ wymusza **ścisłą monotoniczność** przekształcenia w obrębie klasy. Oznacza to, że kolejność par zdjęć pozostaje niezmieniona, a **AUROC dla każdej klasy jest zachowane dokładnie w 100%** — zmienia się wyłącznie skala liczbowych prawdopodobieństw tak, aby odpowiadały częstościom empirycznym.

**Strażnik wycieku:** Stała `FORBIDDEN_VAL_CALIBRATION_MODELS = frozenset({"xrv_densenet121_chex"})` ([calibration.py](../ml/src/evaluation/calibration.py#L15-L45)) podnosi `ValueError`, jeśli funkcja `fit_platt_scaling` zostanie wywołana dla `xrv_densenet121_chex`. Model ten pozostaje przy surowym sigmoidzie (`none_raw_sigmoid`) i własnych opublikowanych progach `xrv_native_op_threshs`.

### 4.3 Matematyka indeksu Youdena J ($J = \text{Czułość} + \text{Swoistość} - 1$)

Po przekształceniu logitów z `val_split.csv` na skalibrowane prawdopodobieństwa, funkcja `find_youden_j_thresholds` ([calibration.py](../ml/src/evaluation/calibration.py#L87-L113)) oblicza krzywą ROC (`roc_curve`) i wyznacza dla każdej patologii próg $t_c^*$, który maksymalizuje indeks Youdena:
$$J(t) = \text{Czułość}(t) + \text{Swoistość}(t) - 1 = \text{TPR}(t) - \text{FPR}(t)$$
$$t_c^* = \arg\max_{t \in (0, 1)} \big(\text{TPR}(t) - \text{FPR}(t)\big)$$
Geometrycznie indeks Youdena wybiera punkt na krzywej ROC najbardziej oddalony w pionie od przekątnej losowej, równoważąc czułość wykrywania i swoistość wykluczania bez arbitralnego założenia `0.50`. Obok progów Youdena w pliku zapisywane są też progi F1-optymalne (`find_f1_optimal_thresholds`), które dla klas rzadkich przyjmują wyższe wartości (np. dla `Cardiomegaly` w Swin-Tiny: `0.3073` vs `0.1399`), faworyzując precyzję kosztem czułości.

### 4.4 Konkretny przykład liczbowy na żywych danych z `calibration_and_thresholds.json`

Wszystkie zamrożone parametry z [calibration_and_thresholds.json](../ml/artifacts/calibration_and_thresholds.json):

| Model | Patologia | $a_c$ | $b_c$ | Próg Youdena J | Próg F1-opt |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | `Atelectasis` | `0.8580` | `-1.3258` | **`0.1946`** (`19,5%`) | `0.2115` |
| `swin_tiny_chexpert` | `Cardiomegaly` | `0.7977` | `-1.8618` | **`0.1399`** (`14,0%`) | `0.3073` |
| `swin_tiny_chexpert` | `Consolidation` | `0.8331` | `-2.4208` | **`0.0712`** (`7,1%`) | `0.1182` |
| `swin_tiny_chexpert` | `Edema` | `0.8476` | `-0.8122` | **`0.2988`** (`29,9%`) | `0.3267` |
| `swin_tiny_chexpert` | `Pleural Effusion` | `0.9275` | `-0.3228` | **`0.4305`** (`43,0%`) | `0.3968` |
| `densenet121_chexpert` | `Atelectasis` | `0.9620` | `-1.3356` | **`0.1969`** (`19,7%`) | `0.1978` |
| `densenet121_chexpert` | `Cardiomegaly` | `0.9248` | `-1.5822` | **`0.1252`** (`12,5%`) | `0.2819` |
| `densenet121_chexpert` | `Consolidation` | `0.9237` | `-2.4780` | **`0.0790`** (`7,9%`) | `0.1239` |
| `densenet121_chexpert` | `Edema` | `0.8962` | `-0.3552` | **`0.2429`** (`24,3%`) | `0.3230` |
| `densenet121_chexpert` | `Pleural Effusion` | `1.0056` | `-0.2943` | **`0.3855`** (`38,6%`) | `0.3848` |

*(Dla `xrv_densenet121_chex` używane są wyłącznie natywne `op_threshs`: `0.1989`, `0.1971`, `0.0571`, `0.1435`, `0.2721` przy `platt_params: null`.)*

**Prześledźmy dwa dokładne rachunki dla `swin_tiny_chexpert` (zgodnie z `apply_platt_scaling`):**
1. **Rzadka klasa `Consolidation` przy surowym logicie $z = -1.0$:**
   - Surowy sigmoid bez kalibracji: $\sigma(-1.0) = \frac{1}{1 + e^{1.0}} = \mathbf{0.2689}$ (`26,89%`). Taka wartość bez kalibracji wygląda jak wysokie podejrzenie konsolidacji, mimo ujemnego logitu.
   - Podstawienie parametrów z JSON ($a = 0.8331$, $b = -2.4208$):
     $$a \cdot z + b = 0.8331 \cdot (-1.0) - 2.4208 = -3.2539$$
     $$P_{\text{cal}} = \frac{1}{1 + \exp(3.2539)} = \mathbf{0.0372}\;(3,72\%)$$
   - Ponieważ `3,72% < 7,12%` (i poniżej $0.75 \times 7,12\% = 5,34\%$), [inference_service.py](../backend/app/services/inference_service.py#L124-L133) zwraca `is_positive = False` oraz `confidence_tier = "LOW"`.
2. **Klasa `Pleural Effusion` przy surowym logicie $z = +0.5$:**
   - Surowy sigmoid: $\sigma(0.5) = \mathbf{0.6225}$ (`62,25%`).
   - Podstawienie parametrów z JSON ($a = 0.9275$, $b = -0.3228$):
     $$a \cdot z + b = 0.9275 \cdot 0.5 - 0.3228 = +0.1410$$
     $$P_{\text{cal}} = \frac{1}{1 + \exp(-0.1410)} = \mathbf{0.5352}\;(53,52\%)$$
   - Ponieważ `53,52% >= 43,05%` (oraz `< 75%`), wynik otrzymuje `is_positive = True`, `confidence_tier = "MODERATE"`.

**Wpływ kalibracji na ECE, Brier Score i *prevalence shift*:**

| Model | Zbiór | Pre-Platt Macro ECE | Post-Platt Macro ECE | Pre-Platt Brier | Post-Platt Brier |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `swin_tiny_chexpert` | `internal_test` | `0.1809` | **`0.0086`** (`-95,2%`) | `0.1641` | **`0.1073`** |
| `densenet121_chexpert` | `internal_test` | `0.1677` | **`0.0095`** (`-94,3%`) | `0.1605` | **`0.1088`** |
| `xrv_densenet121_mimic` | `internal_test` | `0.2523` | **`0.0166`** (`-93,4%`) | `0.2449` | **`0.1405`** |
| `swin_tiny_chexpert` | `gold_test_valid` | `0.1186` | `0.1349` | `0.1319` | `0.1517` |
| `densenet121_chexpert` | `gold_test_valid` | `0.1101` | `0.1394` | `0.1300` | `0.1492` |

Na zbiorze `internal_test` błąd kalibracji spada o ponad `93–95%`. Na zbiorze `gold_test_valid` ($N = 202$) następuje *prevalence shift* — częstość `Atelectasis` rośnie z `18,4%` do `37,1%`, `Cardiomegaly` z `12,9%` do `32,7%`, a `Consolidation` z `7,6%` do `15,8%`, dlatego zgodnie z twierdzeniem Bayesa prawdopodobieństwa bezwarunkowe są niedoszacowane względem tej próby klinicznej bez wpływu na ranking (AUROC).

---

## Rozdział 5: Wyjaśnialność (XAI): Grad-CAM++, strefy anatomiczne i audyt wierności

### 5.1 Jak działa Grad-CAM++ dla CNN i Swin-Tiny

**Intuicja i problem:** Sama wartość prawdopodobieństwa (np. `74,0%`) nie daje lekarzowi ani badaczowi informacji, czy model wykorzystał rzeczywistą zmianę w miąższu płucnym, czy artefakt na brzegu kliszy (np. literę `R`, elektrodę EKG lub cewnik). **Grad-CAM++** (Chattopadhay et al., 2018) ulepsza klasyczny Grad-CAM, ważąc dodatnie gradienty $\text{ReLU}(\partial y^c / \partial A_{ij}^k)$ współczynnikami pikselowymi $\alpha_{ij}^{kc}$ wyliczanymi z wyższych pochodnych cząstkowych:
$$w_k^c = \sum_i \sum_j \alpha_{ij}^{kc} \cdot \text{ReLU}\!\left(\frac{\partial y^c}{\partial A_{ij}^k}\right)$$
Dzięki temu Grad-CAM++ nie uśrednia gradientów równomiernie po całym obrazie, lecz zachowuje wrażliwość na wiele rozproszonych ognisk tej samej patologii (co ma kluczowe znaczenie przy obustronnym obrzęku płuc lub mnogich zagęszczeniach).

**Implementacja i śledzenie kształtów tensorów w [gradcam.py](../ml/src/xai/gradcam.py):**
1. **Warstwa docelowa `DenseNet-121`:** `[base.features.denseblock4.denselayer16]`. Omija się `base.features.norm5`, ponieważ w `timm` po `norm5` wywoływane jest `F.relu(out, inplace=True)` modyfikujące tensor w miejscu, co wywołuje `RuntimeError` przy rejestracji haków wstecznych w PyTorch.
2. **Warstwa docelowa `Swin-Tiny` i `swin_reshape_transform`:** `[base.layers[-1].blocks[-1].norm1]`. Śledzenie kształtów krok po kroku:
   - Wejście modelu: `[1, 3, 224, 224]`
   - Aktywacja warstwy `norm1` w `timm >= 1.0`: `[1, 7, 7, 768]` (`BHWC`, lub `[1, 49, 768]` `BLC`)
   - `swin_reshape_transform` ([gradcam.py](../ml/src/xai/gradcam.py#L21-L31)): permutacja `.permute(0, 3, 1, 2)` dająca `[1, 768, 7, 7]` (`BCHW`) kompatybilne z `pytorch-grad-cam`
   - `GradCAMPlusPlusExplainer.generate_cam`: zwraca mapę `float32` `[224, 224]`, oczyszczoną z `NaN`/`Inf` i znormalizowaną do `[0.0, 1.0]` względem swojego maksimum
   - `render_rgba_heatmap`: dwusześcienne skalowanie (`cv2.INTER_CUBIC`) do `[512, 512]` -> mapowanie kolorów + kanał alpha (`alpha = 0` dla wartości `< 0.15`, liniowo do `max_alpha = 235` dla `1.0`) -> obraz `uint8` `[512, 512, 4]` zakodowany jako `data:image/png;base64,...`.

### 5.2 Podział na 6+1 stref anatomicznych (orientacja radiologiczna)

Moduł [zone_extractor.py](../ml/src/xai/zone_extractor.py) przelicza mapę `[224, 224]` na nazwy stref radiologicznych w standardowej orientacji (lewa strona obrazu = prawa strona pacjenta):

```text
x: 0.00           0.35  0.40         0.60  0.65            1.00
   +---------------+-----+------------+-----+---------------+  y: 0.00
   | Right Upper   |                        | Left Upper    |
   | (P Gorna)     |                        | (L Gorna)     |
   +---------------+-----+------------+-----+---------------+  y: 0.33
   | Right Mid     |  Central /             | Left Mid      |
   | (P Srodkowa)  |  Cardiomediastinal   | (L Srodkowa)  |
   +---------------+  Zone                  +---------------+  y: 0.67
   | Right Lower   |  (Srodpiersie:         | Left Lower    |
   | (P Dolna)     |   x: 0.35-0.65,        | (L Dolna)     |
   |               |   y: 0.30-0.85)        |               |
   +---------------+-----+------------+-----+---------------+  y: 1.00
```

Strefa jest raportowana jako aktywna (`spatial_zones`), gdy jej średnia aktywacja wynosi `>= 0.45` (`activation_threshold`). Jeśli żadna nie przekracza `0.45`, a maksimum mapy przekracza `1e-6`, zwracane są 2 najsilniejsze strefy (`top_k_fallback = 2`). Przykłady na próbkach w [demo_samples/README.md](../demo_samples/README.md):
- `01_pleural_effusion.jpg`: oba modele (`Swin-Tiny` `74,0%`, `DenseNet-121` `75,8%`) wskazują `Right Lower Zone` (prawy kąt przeponowo-żebrowy).
- `02_cardiomegaly_edema.jpg`: oba modele wskazują `Central / Cardiomediastinal Zone` dla `Cardiomegaly` (`80,9%` i `73,2%`).
- `06_model_contrast.jpg`: `Swin-Tiny` wykrywa obustronny `Edema` (`60,7%` powyżej `29,9%`), podczas gdy `DenseNet-121` pozostaje poniżej progu (`20,1%` vs `24,3%`).

### 5.3 Paleta `inferno` i ilościowy audyt wierności XAI

Domyślną paletą jest **`inferno`** (wspierane w API są też `turbo` i `jet`). W przeciwieństwie do skali `jet`, `inferno` jest percepcyjnie równomierne i monotoniczne w luminancji, dzięki czemu nie tworzy fałszywych konturów kolorystycznych na gładkich gradientach aktywacji.

Audyt wierności wykonano w [faithfulness.py](../ml/src/xai/faithfulness.py) i [run_xai_audit.py](../ml/scripts/run_xai_audit.py) dla `swin_tiny_chexpert` na `N = 50` przykładach z `gold_test_valid.csv` ([xai_audit_results.json](../ml/artifacts/xai_audit_results.json)):

| Kontrola wierności XAI | Wynik zmierzony | Punkt odniesienia | Znaczenie |
| :--- | :---: | :---: | :--- |
| **Insertion AUC** (20 kroków na rozmyciu $\sigma = 7.0$) | **`0.5869`** | `0.4653` (losowo) | Zysk **`+0.1216`**: odsłanianie pikseli z mapy najszybciej przywraca pewność modelu. |
| **Deletion AUC** | `0.4983` | `0.4627` (losowo) | Uwaga przesuwana Swin-Tiny zachowuje część sygnału kontekstowego mimo zamazania piku. |
| **Test Adebayo (randomizacja głowy)** | SSIM `0.3594` · Spearman `0.2253` | `< 1.0` | Losowanie wag klasyfikatora wyraźnie zmienia mapę przestrzenną. |
| **Test Adebayo (randomizacja bloku + głowy)** | SSIM **`0.3174`** · Spearman **`0.0000`** | Zero korelacji | Całkowity rozpad korelacji rangowej (`0.0000`) wyklucza działanie jak zwykły filtr krawędzi. |

**Jak dokładnie przebiega audyt w [faithfulness.py](../ml/src/xai/faithfulness.py):**
- **Weryfikacja kauzalna (`compute_insertion_deletion_auc`):** Z oryginalnego tensora `x` tworzone jest rozmyte tło bazowe (`cv2.GaussianBlur` o jądrze `21×21`, $\sigma = 7.0$), a piksele sortowane są malejąco według wartości mapy Grad-CAM++ (`np.argsort(-cam)`). W 20 równomiernych krokach od `0%` do `100%` pikseli wylicza się trajektorie prawdopodobieństwa `sigmoid(model(...))` i całkuje metodą trapezów (`np.trapezoid`). Równolegle liczona jest linia bazowa dla losowej permutacji pikseli (`seed=42`).
- **Kaskadowa randomizacja wag (`run_adebayo_randomization_check`):** Funkcja tworzy głęboką kopię modelu (`copy.deepcopy(model)`), a następnie w etapie 1 zastępuje wagi głowy klasyfikatora rozkładem normalnym ($\sigma = 0.05$, biasy `0`), a w etapie 2 dodatkowo resetuje parametry warstwy docelowej Grad-CAM++ (`layers[-1].blocks[-1].norm1`). Ponowne wygenerowanie map na tym samym wejściu i porównanie przez `ssim` oraz `spearmanr` udowadnia, że wyjaśnienia zależą od wyuczonych reprezentacji transformera.

---

## Rozdział 6: Architektura backendu i bezstanowy przepływ żądania

### 6.1 Cykl życia aplikacji i ścieżka `POST /api/v1/analyze`

Przy starcie aplikacji FastAPI ([main.py](../backend/app/main.py#L42-L52)) funkcja `lifespan` tworzy singleton `ModelRegistry.from_artifacts(settings)` ([model_registry.py](../backend/app/services/model_registry.py#L92-L179)). Ponieważ `model_load_strategy` wynosi domyślnie `"preload"`, oba modele (`densenet121_chexpert` i `swin_tiny_chexpert`) ładowane są do VRAM od razu przy uruchomieniu serwera.

Każde żądanie `POST /api/v1/analyze` ([analyze.py](../backend/app/api/v1/analyze.py#L31-L164)) przechodzi przez następujące etapy:
1. **Wczesna kontrola limitów i czytanie w RAM:** Middleware sprawdza `content-length > max_upload_bytes + 1 MiB` (`413 FILE_SIZE_EXCEEDED`). Następnie `post_analyze` czyta upload w kawałkach po `1 MiB` do RAM, przerywając po przekroczeniu `15 MB` i zwalniając bufory zaraz po zdekodowaniu.
2. **Walidacja binarna i nieblokujące strażniki OOD ([image_validator.py](../backend/app/services/image_validator.py)):**
   - Weryfikacja magicznych bajtów (`PNG_MAGIC` / `JPEG_MAGIC`) zamiast zaufania rozszerzeniu pliku.
   - Ochrona przed bombą dekompresyjną (`Image.MAX_IMAGE_PIXELS = 16_777_216`, tj. `4096×4096`) i za małymi obrazami (`MIN_IMAGE_SIDE = 64 px`).
   - Transpozycja EXIF oraz bezpieczne skalowanie 16-bitowych PNG (`I;16`, `I`, `F`) do `uint8`.
   - Nieblokujące ostrzeżenia OOD w `quality_warnings` ([constants.py](../backend/app/core/constants.py#L35-L43)):
     - `COLOR_IMAGE_DETECTED` (`warning`): średnie nasycenie HSV > `0.12` lub średnia różnica kanałów RGB > `15.0`.
     - `SUSPECTED_NON_CXR_OOD` (`warning`): proporcje boków poza `[0.55, 1.80]`, entropia Shannona < `2.5` bita lub ponad `40%` pikseli `>= 250` na 5-procentowej ramce brzegowej.
     - `LOW_RESOLUTION` (`info`): krótszy bok < `200 px`.
3. **Kontrakt błędów ([errors.py](../backend/app/core/errors.py)):** Każdy błąd zwraca spójny JSON `ErrorResponse` z identyfikatorem `request_id`, obiektem `disclaimer` i nagłówkiem `X-Medical-Disclaimer`:
   - `400 CORRUPTED_IMAGE` / `400 IMAGE_TOO_SMALL`
   - `413 FILE_SIZE_EXCEEDED` / `413 IMAGE_DIMENSIONS_EXCEEDED`
   - `415 UNSUPPORTED_FORMAT`
   - `422 UNKNOWN_MODEL_ID` / `422 INVALID_PARAMETER` / `422 INVALID_REQUEST`
   - `503 MODEL_NOT_LOADED` / `504 INFERENCE_TIMEOUT`

### 6.2 Bezpieczeństwo wielowątkowe GPU w `ModelRegistry`

Obiekty `GradCAMPlusPlusExplainer` przechowują aktywacje i gradienty w hakach PyTorch na instancji modelu, więc współbieżny dostęp dwóch wątków do tego samego modelu uszkodziłby mapy ciepła. W [model_registry.py](../backend/app/services/model_registry.py#L229-L284) rozwiązano to trójwarstwowo:
- Każdy `ModelEntry` ma własny `asyncio.Lock` — równoległe żądania do tego samego `model_id` są kolejkowane (`max_concurrency_observed == 1`), a dwa różne modele mogą pracować jednocześnie.
- Praca blokująca PyTorch działa w dedykowanej puli `ThreadPoolExecutor(max_workers=2)`.
- Przy timeoutcie (`30.0 s`) lub przerwaniu połączenia przez klienta, `run_locked` ustawia `released_by_timeout = True` i przekazuje zwolnienie locka do `fut.add_done_callback(lambda _f: entry.lock.release())` — blokada nie zostanie zwolniona, dopóki wątek roboczy nie zakończy propagacji wstecznej na GPU.

### 6.3 Wydajność inferencji, kontrakt JSON i deterministyczny generator opisu

W [inference_service.py](../backend/app/services/inference_service.py) podgląd `512×512` (`_PREVIEW_LETTERBOX`) ma dokładnie tę samą geometrię marginesów co tensor wejściowy `224×224`, dzięki czemu nakładki Grad-CAM++ nakładają się na radiogram bez żadnego przesunięcia. Dla każdej klasy wyznaczany jest poziom pewności: `HIGH` (`>= max(0.75, thr)`), `MODERATE` (`>= thr`), `BORDERLINE` (`>= 0.75 * thr`) lub `LOW`.

Przykładowa skrócona struktura odpowiedzi `AnalyzeResponse` ([analyze.py](../backend/app/schemas/analyze.py)):
```json
{
  "request_id": "req_a1b2c3d4e5f6",
  "model_used": { "model_id": "swin_tiny_chexpert", "family": "ViT" },
  "quality_warnings": [],
  "predictions": [
    {
      "pathology": "Pleural Effusion",
      "raw_logit": 1.4821,
      "calibrated_probability": 0.7401,
      "threshold": 0.4305,
      "is_positive": true,
      "confidence_tier": "MODERATE"
    }
  ],
  "explainability": {
    "method": "GradCAMPlusPlus",
    "colormap": "inferno",
    "overlay_resolution": [512, 512],
    "heatmaps": {
      "Pleural Effusion": {
        "spatial_zones": ["Right Lower Zone", "Central / Cardiomediastinal Zone"],
        "peak_activation_coords": [0.2411, 0.7857]
      }
    }
  },
  "description": {
    "generator_mode": "template",
    "limitations_notice": "RESEARCH & EDUCATIONAL USE ONLY: ..."
  },
  "disclaimer": { "regulatory_classification": "RESEARCH_AND_EDUCATIONAL_ONLY" }
}
```

`DeterministicTemplateGenerator` ([description_service.py](../backend/app/services/description_service.py)) tworzy raport w ~`0,03 ms` wyłącznie z liczb i stref (bez LLM; tryb `hybrid_llm` zwraca kontrolowane `422`). Zmierzone czasy na RTX 3060 ([thesis_results_summary.md](thesis_results_summary.md#L169-L177)) dla wygrzanego żądania (`positive_or_top1`, 2 mapy): `swin_tiny_chexpert` **`186,88 ms`** (preprocessing `8,67 ms`, forward `15,78 ms`, Grad-CAM++ + PNG `162,40 ms`), `densenet121_chexpert` **`251,67 ms`**. Ponad 85% czasu pochłania propagacja wsteczna Grad-CAM++ i kodowanie PNG, podczas gdy sam forward pass zajmuje `16–29 ms`.

Weryfikacja równoległego bezpieczeństwa w [test_concurrent_gradcam.py](../tests/backend/test_concurrent_gradcam.py) wysyła 5 jednoczesnych żądań `POST /api/v1/analyze` z `explain_classes="all"` i potwierdza zarówno `max_concurrency_observed == 1`, jak i bajtową identyczność zakodowanych map PNG Base64 między równoległymi odpowiedziami na deterministycznym modelu CPU. Osobny test `test_cancelled_run_locked_keeps_lock_until_worker_finishes` wymusza przerwanie zadania w trakcie obliczeń i weryfikuje, że blokada `entry.lock` pozostaje zajęta aż do wywołania `done_callback` po zakończeniu wątku roboczego.

---

## Rozdział 7: Architektura frontendu, decyzje UX i weryfikacja automatyczna

### 7.1 Mapa komponentów i konwencja ciemnego negatoskopu PACS

Frontend w `frontend/src/` realizuje estetykę ciemnego pokoju opisowego (`#000000` tło negatoskopu, `#09090B` panele, `#F59E0B` wyłącznie dla wyników dodatnich oraz alertów OOD):
- [layout.tsx](../frontend/src/app/layout.tsx) i [globals.css](../frontend/src/app/globals.css): zablokowany na desktopie pojedynczy ekran bez przewijania (`lg:h-screen lg:overflow-hidden`) z dostawcami `LanguageProvider` i `DisclaimerProvider`.
- [RadiologyWorkspace.tsx](../frontend/src/components/RadiologyWorkspace.tsx): główny kontroler stanu utrzymujący numer sekwencyjny żądań (`analyzeSeqRef`) oraz `AbortController` (anulowanie przestarzałego żądania przy szybkim przełączeniu modelu lub wgraniu kolejnego zdjęcia), a także globalne skróty klawiszowe `H`, `G`, `1`–`5`.
- [ModelSelector.tsx](../frontend/src/components/ModelSelector.tsx): kompaktowy nagłówek (`<= 48 px`) z przyciskiem `Wgraj plik`, listą modeli (`Swin-Tiny · 0.872` / `DenseNet-121 · 0.875`) i wyborem języka `PL` / `EN`.
- [XRayDropzone.tsx](../frontend/src/components/XRayDropzone.tsx): minimalistyczny stan początkowy (`BRAK AKTYWNEGO BADANIA` / `NO ACTIVE STUDY`) z obsługą drag-and-drop oraz walidacją wstępną w [samples.ts](../frontend/src/lib/samples.ts).
- [GradCamViewer.tsx](../frontend/src/components/GradCamViewer.tsx): kwadratowy negatoskop 1:1 nakładający podgląd `512×512`, mapę Grad-CAM++ `512×512` (suwak krycia `0%–100%`, domyślnie `68%`) i siatkę 6+1 stref SVG, z ujednoliconym monochromatycznym dokiem przycisków (`bg-[#202024] text-zinc-100 border-zinc-600` aktywny / `bg-transparent text-zinc-500 border-zinc-800` nieaktywny).
- [FindingsMatrix.tsx](../frontend/src/components/FindingsMatrix.tsx): posortowana macierz 5 klas z białym znacznikiem progu Youdena J na każdym pasku; kliknięcie wiersza przełącza aktywną patologię i włącza nakładkę mapy.
- [DescriptionPanel.tsx](../frontend/src/components/DescriptionPanel.tsx) i [OodWarningAlert.tsx](../frontend/src/components/OodWarningAlert.tsx): zwięzłe podsumowanie wyników i czytelne alerty OOD.

*(Uwaga: komponenty [DisclaimerBanner.tsx](../frontend/src/components/DisclaimerBanner.tsx) i [DisclaimerConsentModal.tsx](../frontend/src/components/DisclaimerConsentModal.tsx) pozostały w kodzie jako opcjonalne moduły, lecz w aktualnym trybie bezpośredniej stacji roboczej nie są renderowane w drzewie DOM — zgodnie z asercjami [analyze_flow.spec.ts](../tests/e2e/analyze_flow.spec.ts#L95).)*

### 7.2 Przełączanie 5 klas w 0 ms, dwujęzyczność PL/EN i kontrakty Zod

1. **Wszystkie mapy w jednym żądaniu (`explain_classes="all"`):** Przełączanie między 5 patologiami (`1`–`5` lub kliknięcie w `FindingsMatrix`), regulacja suwaka krycia, przełącznik `H` oraz siatka `G` działają natychmiastowo (`0 ms`) wyłącznie po stronie przeglądarki.
   W komponencie [GradCamViewer.tsx](../frontend/src/components/GradCamViewer.tsx#L108-L227) w kwadratowej ramce `aspect-square` (`gradcam-lightbox`) nakładane są dokładnie na siebie trzy warstwy `absolute inset-0` o identycznej geometrii `512×512`:
   - `z-10`: bazowy radiogram `radiograph-preview-img` (`512×512` PNG z dopełnieniem czernią),
   - `z-20`: nakładka `gradcam-heatmap-layer` (`512×512` RGBA PNG z `pointer-events-none` i płynną przezroczystością `opacity: showOverlay ? opacity / 100 : 0`),
   - `z-30`: opcjonalna siatka wektorowa `anatomical-zone-grid` (`<svg viewBox="0 0 100 100">`), której prostokąty (`0..40` dla strony prawej pacjenta, `60..100` dla strony lewej, `35..65 × 30..85` dla śródpiersia) odwzorowują co do procenta współrzędne `RADIOLOGICAL_ZONES` z backendu ([zone_extractor.py](../ml/src/xai/zone_extractor.py)).
2. **Dwujęzyczność PL/EN po stronie klienta:** [LanguageContext.tsx](../frontend/src/context/LanguageContext.tsx) utrzymuje wybór w `localStorage` (`lunka_lang_v1`), a funkcja `buildLocalizedSummary` w [i18n.ts](../frontend/src/lib/i18n.ts#L360-L418) tłumaczy na miejscu etykiety UI, nazwy stref w SVG i zwięzły akapit podsumowania bez ponownego wywoływania backendu.
3. **Walidacja Zod:** [api.ts](../frontend/src/lib/api.ts) waliduje każdą odpowiedź z FastAPI przez schematy w [schemas.ts](../frontend/src/lib/schemas.ts) z timeoutami (`5 s` na bootstrap `/health` i `/models`, `60 s` na `/analyze`). W [RadiologyWorkspace.tsx](../frontend/src/components/RadiologyWorkspace.tsx#L152-L230) licznik sekwencyjny `analyzeSeqRef` w parze z `AbortController` gwarantuje, że jeśli użytkownik zmieni model lub wgra nowe zdjęcie przed zakończeniem poprzedniego zapytania, odpowiedź starsza zostanie odrzucona i nigdy nie nadpisze nowszego stanu widoku.

### 7.3 Uruchamianie lokalne, próbki demonstracyjne i weryfikacja automatyczna

- **Skrypt uruchomieniowy:** [start_lunka.bat](../start_lunka.bat) uruchamia backend `uvicorn` (`0.0.0.0:8000`) i serwer `standalone` Next.js ([start-standalone.mjs](../frontend/scripts/start-standalone.mjs) na `127.0.0.1:3000`), czeka na `/api/v1/health` i otwiera przeglądarkę.
- **Próbki demonstracyjne:** 6 zweryfikowanych obrazów testowych z `gold_test_valid` i `internal_test` znajduje się w [demo_samples/README.md](../demo_samples/README.md) i nie pokrywa się z żadnym pacjentem ze zbioru treningowego ani walidacyjnego:
  - `01_pleural_effusion.jpg` (`internal_test`): izolowany wysięk opłucnowy (`Swin` `74,0%`, `DenseNet` `75,8%`, oba wskazują `Right Lower Zone`).
  - `02_cardiomegaly_edema.jpg` (`internal_test`): kardiomegalia + obrzęk płuc (`Swin` `80,9% / 89,5%`, `DenseNet` `73,2% / 92,2%`, `Central / Cardiomediastinal Zone`).
  - `03_consolidation_atelectasis.jpg` (`internal_test`): niedodma + konsolidacja (`Swin` `49,0% / 8,9%`, `DenseNet` `38,8% / 11,5%`).
  - `04_multi_pathology.jpg` (`gold_test_valid`): złożony przypadek wieloetykietowy (wszystkie 5 klas dodatnich na obu modelach).
  - `05_normal_baseline.jpg` (`gold_test_valid`): obraz prawidłowy bez patologii (`max 1,6%` na Swin, `max 0,9%` na DenseNet).
  - `06_model_contrast.jpg` (`gold_test_valid`): wyraźny kontrast architektur — `Swin-Tiny` wykrywa potwierdzony obrzęk płuc (`60,7%` > `29,9%`), a `DenseNet-121` pozostaje poniżej progu (`20,1%` < `24,3%`).
- **Komplet komend weryfikacyjnych uruchamianych w katalogu głównym:**
  ```powershell
  .venv\Scripts\pytest.exe tests/ -q
  .venv\Scripts\ruff.exe check ml backend tests
  pnpm --dir frontend exec tsc --noEmit
  pnpm --dir frontend run lint
  pnpm --dir frontend run build
  pnpm --dir frontend run test:e2e
  ```
- **Pełna weryfikacja automatyczna (`tests/` i konfiguracja [playwright.config.ts](../frontend/playwright.config.ts)):**
  - `tests/test_env_smoke.py` (18 testów): importy, CUDA `+cu128`, `bfloat16`, reprodukowalność seedów.
  - `tests/ml/` (24 testy): podziały bez wycieku i sumy SHA-256, zakazane augmentacje, etykiety `-1`, Platt + blokada XRV, DeLong, Grad-CAM++, strefy `6+1`, Adebayo i trening dymny.
  - `tests/backend/` (12 testów): kontrakty API, parser RAM, błędy HTTP i OOD, serializacja 5 równoległych żądań (`max_concurrency_observed == 1`), zachowanie locka przy anulowaniu i test na żywych checkpointach na RTX 3060.
  - `tests/e2e/analyze_flow.spec.ts` (2 testy Playwright): pełny cykl przeglądarkowy na serwerze `standalone` + obsługa startu i awarii backendu.

---

## Rozdział 8: Najtrudniejsze pytania na obronę i gotowe odpowiedzi oparte na kodzie

**1. Dlaczego wyniki na `gold_test_valid` (`0.872–0.875`) są wyższe niż na `internal_test` (`0.817–0.823`), skoro `gold_test_valid` nie brał udziału w treningu?**  
Etykiety w `train.csv` CheXpert (z którego wydzielono `internal_test_split.csv`) zostały wyekstrahowane regułowym parserem NLP z opisów tekstowych, więc zawierają szum etykietowania. Zbiór `gold_test_valid.csv` (`N = 202`) ma etykiety ustalone konsensusem trzech certyfikowanych radiologów — brak szumu etykiet podnosi mierzone AUROC mimo braku dostrajania na tym zbiorze.

**2. Dlaczego po kalibracji Platta błąd ECE na `internal_test` spadł do `0.0086–0.0095`, a na `gold_test_valid` wynosi `0.135–0.139`?**  
Jest to klasyczny *prevalence shift*. Parametry Platta dopasowano na `val_split.csv`, który dziedziczy częstości z kohorty treningowej (np. `Atelectasis 18,4%`, `Cardiomegaly 12,9%`, `Consolidation 7,6%`). W próbie `gold_test_valid` udział przypadków dodatnich jest około dwukrotnie większy (`37,1%`, `32,7%`, `15,8%`). Z reguły Bayesa zmiana częstości bazowej przesuwa prawdopodobieństwa bezwarunkowe bez obniżenia zdolności rankingowej (AUROC).

**3. Dlaczego próg operacyjny Youdena J dla `Consolidation` wynosi `7,1%` (`0.0712`), a dla `Pleural Effusion` `43,0%` (`0.4305`)?**  
Ponieważ po skalowaniu Platta prawdopodobieństwa odzwierciedlają rzeczywistą częstość bazową w populacji. `Consolidation` jest najrzadszą klasą (~`7,6%`), a `Pleural Effusion` najczęstszą (~`42,9%`). Indeks Youdena $J = \text{TPR} - \text{FPR}$ wyznacza punkt odcięcia w pobliżu częstości naturalnej klasy; sztywny próg `50%` odrzuciłby niemal wszystkie prawdziwe przypadki konsolidacji.

**4. Dlaczego w modelu `Swin-Tiny` na `internal_test` uzyskano istotnie wyższe AUROC dla `Edema`, `Atelectasis` i `Cardiomegaly` niż w `DenseNet-121`?**  
Test DeLonga ([benchmark_results.json](../ml/artifacts/benchmark_results.json)) wykazuje przewagę `Swin-Tiny` w `Edema` ($p = 5,99 \times 10^{-11}$), `Atelectasis` ($p = 2,19 \times 10^{-4}$) i `Cardiomegaly` ($p = 0,0184$). Zmiany te wymagają zestawienia globalnych proporcji klatki piersiowej albo obustronnego rozkładu nacieków, w czym hierarchiczna uwaga przesuwanego okna ma większe efektywne pole recepcyjne niż lokalne sploty `3×3`. W `Consolidation` ($p = 0,286$) i `Pleural Effusion` ($p = 0,426$) obie architektury są statystycznie równoważne.

**5. Jak zagwarantowano brak wycieku danych pacjentów oraz uczciwość porównania z `TorchXRayVision`?**  
Podział 80/10/10 w [chexpert_splits.py](../ml/src/datasets/chexpert_splits.py) grupuje wszystkie obrazy po `patient_id` (`MultilabelStratifiedKFold`), co weryfikuje `verify_zero_patient_leakage` i plik [split_checksums.sha256](../ml/data/splits/split_checksums.sha256). Ponieważ publiczny `xrv_densenet121_chex` był trenowany na pełnym `train.csv` CheXpert, stała `FORBIDDEN_VAL_CALIBRATION_MODELS` w [calibration.py](../ml/src/evaluation/calibration.py) blokuje jego kalibrację na `val_split`, a benchmark obejmuje go wyłącznie na nieużywanym w treningu `gold_test_valid.csv`.

**6. Dlaczego zrezygnowano z serwowania `TorchXRayVision` w interfejsie użytkownika?**  
Model `xrv_densenet121_chex` osiąga na `gold_test_valid` niższe Macro AUROC (`0.8283` wobec `0.8750` i `0.8724` dla naszych modeli), niską swoistość przy natywnych progach (`0.3972` wobec `0.83–0.84`) i nie może być uczciwie skalibrowany na `val_split.csv`. Pozostawiono go w benchmarkach offline ([thesis_results_summary.md](thesis_results_summary.md)), a aplikacja webowa serwuje dwa spójnie skalibrowane modele (`Swin-Tiny` i `DenseNet-121`).

**7. Dlaczego przy przetwarzaniu obrazów użyto dopełnienia czernią (`PadIfNeeded`) zamiast `CenterCrop`?**  
Zdjęcia CheXpert są prostokątne (`320×390`, `390×320`). Przycinanie środkowe obcina boczne brzegi płuc — czyli kąty przeponowo-żebrowe (`Pleural Effusion`) oraz boczne ściany żeber (`Cardiomegaly`). Sekwencja `LongestMaxSize(224)` + `PadIfNeeded(224, 224, fill=0)` w [transforms.py](../ml/src/datasets/transforms.py) zachowuje 100% anatomii w polu widzenia sieci.

**8. Dlaczego w `DenseNet-121` mapy Grad-CAM++ pobierane są z `denseblock4.denselayer16`, a nie z `features.norm5`?**  
W implementacji `DenseNet` w `timm` po `features.norm5` następuje w metodzie `forward` operacja `F.relu(..., inplace=True)`, która nadpisuje tensor aktywacji w miejscu i wywołuje `RuntimeError` w hakach wstecznych `pytorch-grad-cam`. Warstwa `denselayer16` omija ten problem i zachowuje pełną rozdzielczość przestrzenną `7×7`.

**9. Jak interpretować `Deletion AUC = 0.4983` dla `Swin-Tiny` i skąd pewność, że Grad-CAM++ jest wiarygodny?**  
W teście `Insertion AUC` odsłanianie pikseli z Grad-CAM++ daje wynik `0.5869` wobec `0.4653` dla maskowania losowego (`+0.1216`). Wyższe `Deletion AUC` wynika z globalnej uwagi transformera, która częściowo wnioskuje z otaczającego kontekstu klatki piersiowej po zasłonięciu piku mapy. Decydujący test randomizacji wag Adebayo (po zresetowaniu ostatniego bloku transformera i głowy) obniża korelację rangową Spearmana do **`0.0000`**, wykluczając działanie mapy jako prostego detektora krawędzi.

**10. Dlaczego opis tekstowy nie korzysta z modelu językowego (LLM) i jak chronione są dane pacjentów?**  
`DeterministicTemplateGenerator` ([description_service.py](../backend/app/services/description_service.py)) i `buildLocalizedSummary` ([i18n.ts](../frontend/src/lib/i18n.ts)) gwarantują zero halucynacji, pełną powtarzalność i czas wykonania ~`0,03 ms` offline. Prywatność chroni przetwarzanie w ulotnej pamięci RAM: podniesienie `MultiPartParser.spool_max_size` w [main.py](../backend/app/main.py) powyżej 15 MB zapewnia, że przesłane zdjęcia nigdy nie trafiają na dysk.

**11. Co się dzieje na backendzie przy równoległych żądaniach albo zerwaniu połączenia w trakcie obliczania Grad-CAM++?**  
Każdy model ma niezależny `asyncio.Lock` i pracuje w puli `ThreadPoolExecutor(max_workers=2)` w [model_registry.py](../backend/app/services/model_registry.py). Nawet przy przekroczeniu timeoutu `30 s` lub anulowaniu żądania przez klienta, zwolnienie locka następuje dopiero w callbacku `Future` po zakończeniu obliczeń w wątku PyTorch, co chroni haki Grad-CAM++ przed wyścigiem.

**12. Jak aplikacja zachowuje się przy wgraniu zdjęcia kolorowego, obrazu spoza dziedziny RTG lub pliku uszkodzonego?**  
Pliki o nieprawidłowych magic bytes lub uszkodzone są odrzucane błędami `415 UNSUPPORTED_FORMAT` i `400 CORRUPTED_IMAGE`. Poprawne technicznie obrazy kolorowe, z białym obramowaniem lub o niskiej entropii nie blokują analizy, ale wywołują nieblokujące alerty `COLOR_IMAGE_DETECTED` i `SUSPECTED_NON_CXR_OOD` ([image_validator.py](../backend/app/services/image_validator.py)), wyświetlane w [OodWarningAlert.tsx](../frontend/src/components/OodWarningAlert.tsx).

---

## Dodatek: Mapa szybkiej nawigacji po repozytorium

Poniższa tabela pozwala w trakcie rozmowy z promotorem lub obrony pracy błyskawicznie wskazać właściwy plik źródłowy dla dowolnego zagadnienia:

| Zagadnienie | Główny plik w repozytorium | Testy weryfikujące |
| :--- | :--- | :--- |
| Podział pacjencki i sumy SHA-256 | [chexpert_splits.py](../ml/src/datasets/chexpert_splits.py), [split_checksums.sha256](../ml/data/splits/split_checksums.sha256) | [test_splits_no_leakage.py](../tests/ml/test_splits_no_leakage.py) |
| Transformacje, `PadIfNeeded`, blokada flipów | [transforms.py](../ml/src/datasets/transforms.py) | [test_transforms_and_labels.py](../tests/ml/test_transforms_and_labels.py) |
| Polityka `-1` (`class_specific_lsr`) i `pos_weight` | [chexpert_dataset.py](../ml/src/datasets/chexpert_dataset.py), [losses.py](../ml/src/training/losses.py) | [test_transforms_and_labels.py](../tests/ml/test_transforms_and_labels.py) |
| Budowa modeli i `XRVLogitAdapter` | [factory.py](../ml/src/models/factory.py), [registry_specs.py](../ml/src/models/registry_specs.py) | [test_trainer_smoke.py](../tests/ml/test_trainer_smoke.py) |
| Trening dwuetapowy AMP `bfloat16` | [trainer.py](../ml/src/training/trainer.py), [densenet121_chexpert.yaml](../ml/configs/densenet121_chexpert.yaml), [swin_tiny_chexpert.yaml](../ml/configs/swin_tiny_chexpert.yaml) | [test_trainer_smoke.py](../tests/ml/test_trainer_smoke.py) |
| Kalibracja Platta, progi Youdena J, ECE | [calibration.py](../ml/src/evaluation/calibration.py), [calibration_and_thresholds.json](../ml/artifacts/calibration_and_thresholds.json) | [test_calibration_and_metrics.py](../tests/ml/test_calibration_and_metrics.py) |
| Test DeLonga, bootstrap CI, wykresy ROC/PR | [metrics.py](../ml/src/evaluation/metrics.py), [plots.py](../ml/src/evaluation/plots.py), [benchmark_results.json](../ml/artifacts/benchmark_results.json) | [test_calibration_and_metrics.py](../tests/ml/test_calibration_and_metrics.py) |
| Grad-CAM++, `swin_reshape_transform`, RGBA | [gradcam.py](../ml/src/xai/gradcam.py) | [test_gradcam_shapes.py](../tests/ml/test_gradcam_shapes.py) |
| Ekstrakcja `6+1` stref anatomicznych | [zone_extractor.py](../ml/src/xai/zone_extractor.py) | [test_gradcam_shapes.py](../tests/ml/test_gradcam_shapes.py) |
| Audyt Insertion/Deletion AUC i test Adebayo | [faithfulness.py](../ml/src/xai/faithfulness.py), [xai_audit_results.json](../ml/artifacts/xai_audit_results.json) | [test_gradcam_shapes.py](../tests/ml/test_gradcam_shapes.py) |
| Pamięć RAM multipart i nagłówki disclaimer | [main.py](../backend/app/main.py), [constants.py](../backend/app/core/constants.py), [errors.py](../backend/app/core/errors.py) | [test_health_and_models.py](../tests/backend/test_health_and_models.py) |
| Walidacja magic bytes, 16-bit PNG i OOD | [image_validator.py](../backend/app/services/image_validator.py) | [test_analyze_validation.py](../tests/backend/test_analyze_validation.py) |
| `asyncio.Lock` + `ThreadPoolExecutor` w GPU | [model_registry.py](../backend/app/services/model_registry.py) | [test_concurrent_gradcam.py](../tests/backend/test_concurrent_gradcam.py) |
| Inferencja, przedziały pewności i opis | [inference_service.py](../backend/app/services/inference_service.py), [description_service.py](../backend/app/services/description_service.py) | [test_analyze_validation.py](../tests/backend/test_analyze_validation.py) |
| Stacja PACS, hotkeys, Zod, PL/EN, E2E | [RadiologyWorkspace.tsx](../frontend/src/components/RadiologyWorkspace.tsx), [GradCamViewer.tsx](../frontend/src/components/GradCamViewer.tsx), [i18n.ts](../frontend/src/lib/i18n.ts), [schemas.ts](../frontend/src/lib/schemas.ts) | [analyze_flow.spec.ts](../tests/e2e/analyze_flow.spec.ts) |
| Start lokalny i próbki testowe | [start_lunka.bat](../start_lunka.bat), [demo_samples/README.md](../demo_samples/README.md) | — |
