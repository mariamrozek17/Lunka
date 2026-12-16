# Przewodnik techniczny i architektoniczny po projekcie LUNKA

Dokument opisuje kompletną architekturę, przepływ danych, decyzje inżynierskie oraz założenia uczenia maszynowego systemu **LUNKA** (*„Aplikacja wspomagająca analizę obrazów RTG klatki piersiowej z wykorzystaniem sieci neuronowych”*). Każde odwołanie do metryk, progów i mechanizmów w kodzie jest oparte bezpośrednio na aktualnej implementacji w repozytorium.

---

## 1. Cel systemu i filozofia projektowa

### 1.1 Problem kliniczny i zakres klas

System rozwiązuje zadanie **wieloetykietowej klasyfikacji** frontalnych zdjęć RTG klatki piersiowej (CXR) w pięciu klasach konkursowych zbioru CheXpert ([registry_specs.py](../ml/src/models/registry_specs.py)):

1. **Atelectasis (Niedodma)** — zapadnięcie miąższu płuca i lokalne zwiększenie wysycenia, często wtórne do ucisku przez płyn.
2. **Cardiomegaly (Kardiomegalia)** — powiększenie sylwetki serca (ocena globalna względem szerokości klatki piersiowej).
3. **Consolidation (Konsolidacja)** — zagęszczenia pęcherzykowe zacierające rysunek naczyniowy.
4. **Edema (Obrzęk płuc)** — obustronne, rozlane zacienienia okołownękowe.
5. **Pleural Effusion (Wysięk opłucnowy)** — gromadzenie płynu w jamie opłucnej, widoczne głównie u podstawy płuc i w kątach przeponowo-żebrowych.

Wybór wieloetykietowej predykcji niezależnych prawdopodobieństw (`BCEWithLogitsLoss`, brak `Softmax` między klasami) wynika z faktu, że patologie klatki piersiowej bardzo często współwystępują na jednym zdjęciu.

### 1.2 Charakter badawczo-edukacyjny i wymuszenia architektoniczne

Oprogramowanie jest **prototypem badawczo-edukacyjnym**, a nie certyfikowanym wyrobem medycznym (brak certyfikacji FDA i CE MDR). Granica ta jest wymuszona w warstwie transportowej i obliczeniowej:

- **Brak trwałego zapisu obrazów na dysku:** W [main.py](../backend/app/main.py#L35-L40) limit `MultiPartParser.spool_max_size` w Starlette jest podniesiony powyżej `max_upload_bytes + 2 MiB` (domyślnie limit uploadu wynosi 15 MB w [config.py](../backend/app/core/config.py#L32)). Dzięki temu wgrywane pliki nie są zrzucane do plików tymczasowych na dysku, lecz odczytywane strumieniowo w porcjach po 1 MiB do pamięci RAM i usuwane po zakończeniu żądania ([analyze.py](../backend/app/api/v1/analyze.py#L65-L93)).
- **Obowiązkowe metadane regulacyjne w API:** Middleware HTTP w [main.py](../backend/app/main.py#L96-L99) wstrzykuje nagłówek `X-Medical-Disclaimer: RESEARCH-AND-EDUCATIONAL-USE-ONLY` do każdej odpowiedzi pod `/api/v1/*`. Wszystkie schematy odpowiedzi, w tym struktury błędów w [errors.py](../backend/app/core/errors.py#L40-L62), zawierają obiekt `disclaimer` (`regulatory_classification: "RESEARCH_AND_EDUCATIONAL_ONLY"`), a raport tekstowy dołącza `LIMITATIONS_NOTICE` ([constants.py](../backend/app/core/constants.py#L10-L23)).

### 1.3 Dlaczego architektura lokalna zamiast notatników Colab

Zamiast jednorazowych skryptów w Google Colab zbudowano dwuwarstwową aplikację lokalną (**FastAPI + PyTorch** oraz **Next.js standalone**):

- **Kontrakt i walidacja:** Backend eksponuje ścisłe kontrakty Pydantic v2 (`GET /api/v1/health`, `GET /api/v1/models`, `POST /api/v1/analyze`), weryfikowane po stronie klienta przez schematy Zod w [schemas.ts](../frontend/src/lib/schemas.ts).
- **Bezpieczeństwo GPU przy równoległych żądaniach:** Uruchomienie na lokalnym GPU (RTX 3060 12 GB) wymaga serializacji wywołań Grad-CAM++ na tym samym modelu za pomocą `asyncio.Lock` i ograniczonej puli wątków ([model_registry.py](../backend/app/services/model_registry.py)), czego nie zapewniają proste skrypty demonstracyjne.
- **Powtarzalne uruchomienie:** Środowisko jest przypięte przez [pyproject.toml](../pyproject.toml), [uv.lock](../uv.lock), [pnpm-lock.yaml](../frontend/pnpm-lock.yaml), [docker-compose.yml](../docker-compose.yml) oraz skrypt [start_lunka.bat](../start_lunka.bat).

---

## 2. Dane, zapobieganie wyciekowi i przetwarzanie wstępne (`ml/`)

### 2.1 Zbiór `CheXpert-v1.0-small` i filtracja projekcji `Frontal`

Podstawowym zbiorem jest `CheXpert-v1.0-small` (~11,5 GB po rozpakowaniu, 223 414 obrazów treningowych i 234 oficjalne obrazy walidacyjne). W [chexpert_splits.py](../ml/src/datasets/chexpert_splits.py#L34-L46) funkcja `filter_frontal_views` odrzuca wszystkie projekcje boczne (`Lateral`) i zostawia wyłącznie radiogramy przednio-tylne/tylno-przednie (`Frontal`). Projekcje boczne mają zupełnie inną geometrię anatomiczną i nakładanie struktur niż zdjęcia frontalne, więc mieszanie ich w jednym klasyfikatorze 2D pogorszyłoby zarówno klasyfikację, jak i interpretowalność map przestrzennych.

### 2.2 Podział na poziomie pacjenta i weryfikacja SHA-256

Pojedynczy pacjent w CheXpert posiada często wiele badań i powtórnych zdjęć. Podział losowy na poziomie pojedynczego obrazu prowadziłby do wycieku cech anatomicznych pacjenta (sylwetki, implantów, przewlekłej kardiomegalii) między treningiem a testem.

W [chexpert_splits.py](../ml/src/datasets/chexpert_splits.py#L49-L113):
1. Z kolumny `Path` wyodrębniany jest identyfikator `patient_id` wyrażeniem regularnym `patient\d+`.
2. Na poziomie unikalnych pacjentów agreguje się obecność 5 patologii i uruchamia `MultilabelStratifiedKFold(n_splits=10, shuffle=True, random_state=42)` z biblioteki `iterative-stratification`:
   - Fold `0` (10% pacjentów) -> `val_split.csv`
   - Fold `1` (10% pacjentów) -> `internal_test_split.csv`
   - Foldy `2..9` (80% pacjentów) -> `train_split.csv`
   - Oficjalny zbiór `valid.csv` (po filtracji `Frontal`) -> `gold_test_valid.csv` (oceniany konsensusem 3 radiologów)
3. Funkcja `verify_zero_patient_leakage` sprawdza rozłączność zbiorów `patient_id` między wszystkimi 4 partycjami, a `save_splits_with_checksums` zapisuje skróty SHA-256 w [split_checksums.sha256](../ml/data/splits/split_checksums.sha256).

Zweryfikowane liczności zamrożonych podziałów w `ml/data/splits/`:

| Plik podziału | Liczba obrazów (`Frontal`) | Unikalni pacjenci | Rola w potoku |
| :--- | :---: | :---: | :--- |
| `train_split.csv` | 152 968 | 51 627 | Trening sieci i estymacja `pos_weight` |
| `val_split.csv` | 18 739 | 6 453 | Early stopping, dopasowanie Platta i progów Youdena J |
| `internal_test_split.csv` | 19 320 | 6 454 | Główny zbiór testowy o dużej mocy statystycznej (DeLong, ECE) |
| `gold_test_valid.csv` | 202 | 200 | Niezależny benchmark kliniczny (konsensus 3 radiologów) |

### 2.3 Medycznie poprawne transformacje i zakazane augmentacje

W [transforms.py](../ml/src/datasets/transforms.py#L19-L86) zdefiniowano jawnie listę `FORBIDDEN_AUGMENTATION_TYPES`: `VerticalFlip`, `HorizontalFlip`, `RandomRotate90`, `Transpose`, `RandomResizedCrop`, `ColorJitter`, `InvertImg` (egzekwowaną przez test automatyczny w [test_transforms_and_labels.py](../tests/ml/test_transforms_and_labels.py)):

- **Brak `VerticalFlip`:** Odwrócenie góra–dół odwraca kierunek grawitacji (płyn opłucnowy znalazłby się w szczytach płuc).
- **Brak `HorizontalFlip`:** Odwrócenie lewo–prawo sztucznie tworzy dekstrokardię, psuje priory `Cardiomegaly` i unieważnia podział na prawe i lewe pole płucne w Grad-CAM++.
- **Brak agresywnego `RandomResizedCrop`:** Przycięcie brzegów może usunąć kąty przeponowo-żebrowe (`Pleural Effusion`) lub boczne granice żeber potrzebne do oceny wskaźnika sercowo-płucnego (`Cardiomegaly`).

Zamiast przycinania potok stosuje `LongestMaxSize(max_size=224, interpolation=cv2.INTER_AREA)` oraz `PadIfNeeded(min_height=224, min_width=224, fill=0)`, zachowując oryginalne proporcje klatki piersiowej. W treningu dopuszczone są wyłącznie łagodne przekształcenia: `Affine(scale=(0.92, 1.08), translate_percent=(-0.05, 0.05), rotate=(-10, 10))`, `RandomBrightnessContrast(0.15)` i `GaussNoise(std_range=(0.01, 0.03))`. Filtr CLAHE jest wyłączony (`use_clahe: false` w konfiguracjach YAML), aby nie zniekształcać niskoczęstotliwościowych różnic wysycenia w `Edema` i `Consolidation`.

### 2.4 Niepewne etykiety (`-1`) i niezbalansowanie klas

W CheXpert niejednoznaczne sformułowania w opisach radiologicznych są kodowane jako `-1`. W [chexpert_dataset.py](../ml/src/datasets/chexpert_dataset.py#L31-L85) zaimplementowano politykę `class_specific_lsr` (aktywną w obu plikach konfiguracyjnych treningu):
- Podczas treningu (`is_eval=False`): etykiety `-1` dla `Atelectasis`, `Edema` i `Pleural Effusion` są mapowane na `0.80` (`U-Ones` z wygładzeniem LSR), natomiast dla `Cardiomegaly` i `Consolidation` na `0.15` (`U-Zeros` z wygładzeniem LSR). Zapobiega to nadmiernej pewności logitów przy niepewnych opisach.
- Podczas walidacji i testu (`is_eval=True`): niepewne etykiety `-1` są maskowane (`mask = 0.0`), więc wszystkie metryki liczone są wyłącznie na jednoznacznych etykietach `0` i `1`.

Niezbalansowanie klas (np. ~7,6% pozytywnych przypadków dla `Consolidation` na `internal_test` wobec ~42,9% dla `Pleural Effusion`) korygowane jest w funkcji straty `MaskedBCEWithLogitsLoss` ([losses.py](../ml/src/training/losses.py)) przez wektor wag `pos_weight[c] = N_neg[c] / max(N_pos[c], 1)` wyznaczony wyłącznie na `train_split.csv` i przycięty do przedziału `[1.0, 10.0]` (`compute_pos_weights`).

---

## 3. Architektury modeli i trening (`DenseNet-121` vs `Swin-Tiny` vs `XRV Ref`)

### 3.1 Dobór architektur

W [factory.py](../ml/src/models/factory.py) i [registry_specs.py](../ml/src/models/registry_specs.py) zestawiono dwie uzupełniające się rodziny sieci:

- **`densenet121_chexpert`** (`timm`: `densenet121.ra_in1k`, ~7,98M parametrów) — klasyczna sieć splotowa (CNN) stanowiąca punkt odniesienia od czasów CheXNet. Gęste połączenia warstw zachowują drobnoziarniste cechy tekstury miąższu płuc.
- **`swin_tiny_chexpert`** (`timm`: `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`, ~28,3M parametrów) — hierarchiczny Vision Transformer z przesuwanymi oknami uwagi (*shifted-window self-attention*). Buduje wieloskalowe mapy cech i łatwiej integruje globalne relacje przestrzenne (np. stosunek szerokości serca do klatki piersiowej lub obustronny obrzęk).

### 3.2 Przebieg treningu i zużycie zasobów

Trener w [trainer.py](../ml/src/training/trainer.py) realizuje schemat dwuetapowy skonfigurowany w [densenet121_chexpert.yaml](../ml/configs/densenet121_chexpert.yaml) oraz [swin_tiny_chexpert.yaml](../ml/configs/swin_tiny_chexpert.yaml):

- **Etap 1 (epoka 1):** zamrożony szkielet (`set_backbone_trainable(model, False)`), trening wyłącznie nowej warstwy klasyfikatora (`Dropout(0.2) -> Linear(..., 5)`, `lr = 1e-3`). Chroni to pretrenowane wagi przed dużymi gradientami z losowo zainicjowanej głowy.
- **Etap 2 (epoki 2–12):** odblokowanie całej sieci z różnymi stopami uczenia (`DenseNet-121`: szkielet `1e-4`, głowa `5e-4`, `weight_decay = 0.01`, `batch_size = 64`; `Swin-Tiny`: szkielet `5e-5`, głowa `3e-4`, `weight_decay = 0.05`, `drop_path_rate = 0.2`, `batch_size = 32`, `grad_accum_steps = 2`). Oba modele mają identyczny efektywny rozmiar batcha równy **64**, harmonogram `CosineAnnealingLR` (`eta_min = 1e-6`) z 5% rozgrzewką liniową, przycinanie normy gradientu `1.0`, precyzję mieszaną `bfloat16` (natywną dla RTX 3060 Ampere) oraz early stopping (`patience = 4`) na Macro AUROC z `val_split.csv`.

Zarejestrowane przebiegi w [densenet121_chexpert/training_summary.json](../ml/artifacts/checkpoints/densenet121_chexpert/training_summary.json) i [swin_tiny_chexpert/training_summary.json](../ml/artifacts/checkpoints/swin_tiny_chexpert/training_summary.json):

| Model ID | Najlepsza epoka | Najlepsze Val Macro AUROC | Szczytowe zużycie VRAM | Rozmiar checkpointu `best.pt` |
| :--- | :---: | :---: | :---: | :---: |
| `densenet121_chexpert` | `5 / 9` | `0.8129` | `4225,76 MB` | `27,09 MB` |
| `swin_tiny_chexpert` | `12 / 12` | `0.8178` | `2678,96 MB` | `105,05 MB` |

### 3.3 Rola modelu referencyjnego `TorchXRayVision` (`XRV Ref`)

Biblioteka `torchxrayvision` dostarcza publiczne wagi medyczne `densenet121-res224-chex` (`xrv_densenet121_chex`, trenowane na `train.csv` CheXpert) oraz `densenet121-res224-mimic_ch` (`xrv_densenet121_mimic`, trenowane na MIMIC-CXR). W [factory.py](../ml/src/models/factory.py#L22-L73) adapter `XRVLogitAdapter`:
- mapuje 5 klas docelowych z 18-klasowego wyjścia XRV (w tym nazwę `"Effusion"` na `"Pleural Effusion"`),
- wymusza `op_threshs = None` i `apply_sigmoid = False`, aby uzyskać czyste, nieprzeskalowane surowe logity (domyślna funkcja `op_norm` w XRV zniekształca rozkład prawdopodobieństw i gradienty dla Grad-CAM++).

**Izolacja przed wyciekiem i serwowanie w aplikacji:**
- Ponieważ wagi `xrv_densenet121_chex` zostały wytrenowane na pełnym `train.csv` CheXpert (z którego pochodzą nasze `val_split.csv` i `internal_test_split.csv`), stała `FORBIDDEN_VAL_CALIBRATION_MODELS = {"xrv_densenet121_chex"}` w [calibration.py](../ml/src/evaluation/calibration.py#L15-L45) rzuca wyjątek przy próbie dopasowania na nich kalibracji Platta. Model ten jest ewaluowany wyłącznie na nieużywanym podczas treningu `gold_test_valid.csv` przy użyciu surowego `sigmoid(logits)` i natywnych progów XRV.
- W aplikacji webowej serwowane są **wyłącznie dwa własne, skalibrowane modele** (`densenet121_chexpert` i `swin_tiny_chexpert`), co wymuszają [config.py](../backend/app/core/config.py#L35-L39) oraz strażnik w [model_registry.py](../backend/app/services/model_registry.py#L110-L113). Modele XRV pozostają elementem porównawczym w benchmarkach offline w [thesis_results_summary.md](thesis_results_summary.md) i [benchmark_results.json](../ml/artifacts/benchmark_results.json):

| Model | Zbiór `internal_test` (`N = 19 320`) Macro AUROC [95% CI] | Zbiór `gold_test_valid` (`N = 202`) Macro AUROC [95% CI] | `gold_test_valid` Macro PR-AUC |
| :--- | :---: | :---: | :---: |
| `swin_tiny_chexpert` | **`0.8229`** `[0.8177, 0.8276]` | `0.8724` `[0.8448, 0.8948]` | `0.7284` |
| `densenet121_chexpert` | `0.8173` `[0.8122, 0.8219]` | **`0.8750`** `[0.8466, 0.8977]` | **`0.7427`** |
| `xrv_densenet121_chex` | — *(wykluczony z powodu treningu na `train.csv`)* | `0.8283` `[0.7964, 0.8580]` | `0.6307` |
| `xrv_densenet121_mimic` | `0.6680` `[0.6612, 0.6745]` | `0.7558` `[0.7173, 0.7950]` | `0.4843` |

W dwustronnym teście DeLonga na zbiorze `internal_test` ([metrics.py](../ml/src/evaluation/metrics.py), [thesis_results_summary.md](thesis_results_summary.md#L119-L133)) `swin_tiny_chexpert` osiąga statystycznie istotną przewagę nad `densenet121_chexpert` w `Atelectasis` (`p = 2,19e-4`), `Cardiomegaly` (`p = 0,0184`) i `Edema` (`p = 5,99e-11`), przy braku istotnej różnicy w `Consolidation` (`p = 0,2862`) i `Pleural Effusion` (`p = 0,4262`).

---

## 4. Kalibracja prawdopodobieństw i progi decyzyjne (Platt Scaling + Indeks Youdena J)

### 4.1 Dlaczego surowe logity i próg `0.5` nie działają

Zastosowanie wag `pos_weight > 1` w funkcji straty sztucznie przesuwa log-szanse wyjściowe w górę o `ln(pos_weight)`. Bez korekty sieć zwraca zawyżone wartości `sigmoid(z)`, które nie odpowiadają rzeczywistej częstości występowania choroby. Dodatkowo próg `0.5` jest nieadekwatny przy niezbalansowaniu klas (np. dla konsolidacji o częstości ~7,6% optymalny punkt kompromisu czułości i swoistości leży znacznie niżej).

### 4.2 Kalibracja Platta i progi Youdena J

W [calibration.py](../ml/src/evaluation/calibration.py#L30-L113) wyłącznie na podstawie logitów ze zbioru walidacyjnego `val_split.csv` dopasowywane są dla każdej z 5 klas:
1. **Parametry skalowania Platta `(a_c, b_c)`:** minimalizujące ujemną log-wiarygodność (BCE) metodą `L-BFGS-B` z ograniczeniem `a_c >= 1e-4` (`p_cal = sigmoid(a_c * z_c + b_c)`). Ponieważ funkcja jest ściśle rosnąca, zachowuje kolejność predykcji, więc **AUROC pozostaje identyczne w 100%**.
2. **Progi Youdena J:** wartość odcięcia maksymalizująca `Sensitivity(t) + Specificity(t) - 1`.

Zamrożone progi w [calibration_and_thresholds.json](../ml/artifacts/calibration_and_thresholds.json):

| Patologia | Próg Youdena J (`swin_tiny_chexpert`) | Próg Youdena J (`densenet121_chexpert`) |
| :--- | :---: | :---: |
| `Atelectasis` | `0.1946` (`19,5%`) | `0.1969` (`19,7%`) |
| `Cardiomegaly` | `0.1399` (`14,0%`) | `0.1252` (`12,5%`) |
| `Consolidation` | `0.0712` (`7,1%`) | `0.0790` (`7,9%`) |
| `Edema` | `0.2988` (`29,9%`) | `0.2429` (`24,3%`) |
| `Pleural Effusion` | `0.4305` (`43,0%`) | `0.3855` (`38,6%`) |

### 4.3 Spadek ECE i zjawisko *prevalence shift*

Na zbiorze `internal_test` kalibracja Platta redukuje błąd kalibracji (Macro ECE, 15 przedziałów) o ponad 93%:
- `swin_tiny_chexpert`: `0.1809 -> 0.0086` (`-95,2%`), Brier score `0.1641 -> 0.1073`
- `densenet121_chexpert`: `0.1677 -> 0.0095` (`-94,3%`), Brier score `0.1605 -> 0.1088`
- `xrv_densenet121_mimic`: `0.2523 -> 0.0166` (`-93,4%`), Brier score `0.2449 -> 0.1405`

Na niezależnym zbiorze `gold_test_valid` (`N = 202`) Macro ECE po kalibracji wynosi `0.1349` (Swin-Tiny) i `0.1394` (DenseNet-121). Wynika to z klasycznego przesunięcia częstości a priori (*prevalence shift*): w małym zbiorze walidacyjnym Stanforda częstość `Atelectasis` (`37,1%`), `Cardiomegaly` (`32,7%`) i `Consolidation` (`15,8%`) jest około dwukrotnie wyższa niż w kohorcie `train`/`val` (`18,4%`, `12,9%`, `7,6%`), co przesuwa kalibrację absolutną bez wpływu na zdolność dyskryminacji (AUROC `0.872–0.875`).

---

## 5. Wyjaśnialność (XAI): Grad-CAM++, 6+1 stref anatomicznych i audyt wierności

### 5.1 Wybór warstw docelowych i adaptacja Swin-Tiny

W [gradcam.py](../ml/src/xai/gradcam.py#L21-L49) funkcja `get_gradcam_target_layers` przypisuje odpowiednie warstwy dla biblioteki `pytorch-grad-cam` (`GradCAMPlusPlus`):
- **`DenseNet-121`:** Warstwa `base.features.denseblock4.denselayer16` zamiast końcowego `features.norm5`. Wybór ten omija błąd wykonania PyTorch (`RuntimeError` dla haków wstecznych przy operacji `ReLU(inplace=True)` następującej bezpośrednio po `norm5`).
- **`Swin-Tiny`:** Warstwa `base.layers[-1].blocks[-1].norm1` w parze z funkcją `swin_reshape_transform`, która permutuje tensory aktywacji z formatu 4D `BHWC` (używanego przez `timm >= 1.0`, np. `[B, 7, 7, 768]`) lub 3D `BLC` (`[B, 49, 768]`) do standardowego formatu splotowego `BCHW` (`[B, 768, 7, 7]`).

Surowe mapy `[0, 1]` są skalowane dwusześciennie do rozdzielczości `512×512` w funkcji `render_rgba_heatmap`. Wartości poniżej progu szumu `alpha_threshold = 0.15` otrzymują pełną przezroczystość (`alpha = 0`), a pozostałe są skalowane liniowo do `max_alpha = 235`.

### 5.2 Ekstrakcja 6+1 stref anatomicznych

Moduł [zone_extractor.py](../ml/src/xai/zone_extractor.py) dzieli znormalizowaną mapę na 7 obszarów zgodnie z **konwencją radiologiczną** (lewa strona obrazu na ekranie odpowiada prawej stronie pacjenta):
- Prawe pole płucne (`x ∈ [0.00, 0.40]`): `Right Upper Zone` (`y: 0.00–0.33`), `Right Mid Zone` (`0.33–0.67`), `Right Lower Zone` (`0.67–1.00`).
- Lewe pole płucne (`x ∈ [0.60, 1.00]`): `Left Upper Zone`, `Left Mid Zone`, `Left Lower Zone` (identyczne przedziały `y`).
- `Central / Cardiomediastinal Zone` (`x ∈ [0.35, 0.65]`, `y ∈ [0.30, 0.85]`).

Strefa jest raportowana jako aktywna, gdy średnia aktywacja w jej prostokącie osiąga co najmniej `0.45` (z mechanizmem zapasowym `top_k_fallback = 2` zwracającym 2 najsilniejsze strefy, jeśli żadna nie przekracza `0.45`).

### 5.3 Paleta `inferno` i ilościowy audyt wierności

Domyślną paletą jest **`inferno`** (wspierane w backendzie są także `turbo` i `jet`). W odróżnieniu od klasycznego `jet`, `inferno` jest percepcyjnie równomierne (*perceptually uniform*) i monotoniczne w luminancji, dzięki czemu nie tworzy sztucznych prążków sugerujących ostre granice zmian na obrazie medycznym.

Audyt wierności w [faithfulness.py](../ml/src/xai/faithfulness.py) oraz [run_xai_audit.py](../ml/scripts/run_xai_audit.py) został przeprowadzony dla `swin_tiny_chexpert` na `N = 50` przykładach z `gold_test_valid.csv` ([xai_audit_results.json](../ml/artifacts/xai_audit_results.json)):

| Metryka audytu XAI | Wynik | Wartość odniesienia | Interpretacja |
| :--- | :---: | :---: | :--- |
| **Insertion AUC** (20 kroków na rozmytym tle) | **`0.5869`** | `0.4653` (kolejność losowa) | Odsłanianie pikseli o najwyższej aktywacji Grad-CAM++ odbudowuje pewność modelu o `+0.1216` szybciej niż losowe. |
| **Deletion AUC** | `0.4983` | `0.4627` (kolejność losowa) | Przesuwana uwaga w Swin-Tiny utrzymuje część kontekstu globalnego mimo zamazania szczytowych pikseli. |
| **Test Adebayo (randomizacja głowy)** | SSIM `0.3594` · Spearman `0.2253` | `< 1.0` | Losowanie wag klasyfikatora wyraźnie zmienia mapę przestrzenną. |
| **Test Adebayo (randomizacja bloku + głowy)** | SSIM **`0.3174`** · Spearman **`0.0000`** | Brak korelacji rangowej | Całkowity spadek korelacji rangowej Spearmana do `0.0000` potwierdza, że Grad-CAM++ zależy od wyuczonych reprezentacji, a nie działa jak prosty detektor krawędzi. |

---

## 6. Architektura backendu i bezstanowy przepływ żądania (`backend/`)

Cały cykl pojedynczego wywołania `POST /api/v1/analyze` w [analyze.py](../backend/app/api/v1/analyze.py) przebiega w trzech etapach:

1. **Walidacja wejścia i heurystyki OOD ([image_validator.py](../backend/app/services/image_validator.py)):**
   - Weryfikacja sygnatury binarnej pliku (`PNG_MAGIC` lub `JPEG_MAGIC`) niezależnie od rozszerzenia i nagłówka MIME.
   - Ochrona przed bombą dekompresyjną (`Image.MAX_IMAGE_PIXELS = 16_777_216`, czyli `4096×4096`) i zbyt małymi obrazami (`MIN_IMAGE_SIDE = 64 px`).
   - Transpozycja według EXIF (`ImageOps.exif_transpose`) oraz bezpieczne skalowanie 16-bitowych obrazów PNG (`I;16`, `I`, `F`) do zakresu `uint8`.
   - Nieblokujące ostrzeżenia OOD (nie przerywają analizy, trafiają do `quality_warnings`):
     - `COLOR_IMAGE_DETECTED`: średnie nasycenie HSV > `0.12` lub średnia różnica kanałów RGB > `15.0`.
     - `SUSPECTED_NON_CXR_OOD`: proporcje poza `[0.55, 1.80]`, entropia Shannona < `2.5` bita lub ponad `40%` bardzo jasnych pikseli (`>= 250`) na 5-procentowej ramce brzegowej.
     - `LOW_RESOLUTION`: krótszy bok poniżej `200 px`.

2. **Kolejkowanie i bezpieczeństwo wątków GPU ([model_registry.py](../backend/app/services/model_registry.py)):**
   - `ModelRegistry` przechowuje wczytane w fazie `lifespan` modele wraz z ich instancjami `GradCAMPlusPlusExplainer` (które przechowują haki PyTorch i nie są bezpieczne wielowątkowo).
   - Metoda `run_locked` pobiera per-modelowy `asyncio.Lock`, a następnie deleguje obliczenia do dedykowanej puli `ThreadPoolExecutor(max_workers=2)`.
   - W przypadku przekroczenia czasu (`inference_timeout_seconds = 30.0`) lub rozłączenia klienta blokada **nie jest zwalniana przedwcześnie** — własność locka przejmuje callback `fut.add_done_callback(...)`, aby wątek roboczy zdążył bezpiecznie dokończyć przebieg wsteczny Grad-CAM++ na GPU.

3. **Inferencja, rendering i deterministyczny opis ([inference_service.py](../backend/app/services/inference_service.py), [description_service.py](../backend/app/services/description_service.py)):**
   - Tworzony jest podgląd bazowy `display_preview_base64` (`512×512` grayscale PNG z zachowaniem proporcji i czarnym dopełnieniem) dopasowany geometrycznie 1:1 do tensora `224×224` podawanego do modelu.
   - Z surowych logitów wyliczane są prawdopodobieństwa Platta, flaga `is_positive` (`prob >= threshold`) oraz przedział pewności (`HIGH`, `MODERATE`, `BORDERLINE`, `LOW`), a lista predykcji jest sortowana malejąco.
   - Dla wybranych klas (z frontendu zawsze `explain_classes="all"`) obliczane są mapy Grad-CAM++ i strefy anatomiczne.
   - `DeterministicTemplateGenerator` (`generator_mode="template"`) buduje podsumowanie bez użycia modeli językowych (zero halucynacji), wykorzystując wyłącznie skalibrowane liczby, progi i strefy z Grad-CAM++. Tryb `hybrid_llm` zwraca kontrolowany błąd `422 INVALID_PARAMETER`.

---

## 7. Architektura frontendu i decyzje UX (`frontend/`)

### 7.1 Ciemny negatoskop PACS i minimalizm interfejsu

Interfejs w [layout.tsx](../frontend/src/app/layout.tsx) i [RadiologyWorkspace.tsx](../frontend/src/components/RadiologyWorkspace.tsx) wykorzystuje paletę ciemnego pokoju opisowego (`#000000` tło zdjęcia, `#09090B` panele, bursztyn `#F59E0B` zarezerwowany wyłącznie dla sygnałów powyżej progu oraz alertów OOD). Na desktopie wysokość jest zablokowana w obrębie jednego ekranu (`lg:h-screen lg:overflow-hidden`), dzięki czemu radiogram i cała macierz 5 wyników mieszczą się bez przewijania strony.

Zbędna ornamentyka została zredukowana:
- Nagłówek w [ModelSelector.tsx](../frontend/src/components/ModelSelector.tsx) ma maksymalnie 48 px wysokości i mieści tylko trzy kontrolki (`Wgraj plik`, wybór modelu `Swin-Tiny · 0.872` / `DenseNet-121 · 0.875`, język `PL` / `EN`).
- W dolnym doku [GradCamViewer.tsx](../frontend/src/components/GradCamViewer.tsx#L276-L310) oba przyciski przełączające (`MAPA CIEPŁA · <KLASA>` i `SIATKA 6 STREF`) mają ujednolicony monochromatyczny styl (`bg-[#202024] text-zinc-100 border-zinc-600` w stanie aktywnym; `bg-transparent text-zinc-500 border-zinc-800` w stanie nieaktywnym).
- Stany oczekiwania wyświetlają czysty, monochromatyczny spinner z pojedynczą etykietą (`Ładowanie...` / `Analizowanie...`).

### 7.2 Przełączanie 5 klas w 0 ms (`explain_classes="all"`)

Frontend wysyła żądanie z parametrem `explain_classes="all"` ([RadiologyWorkspace.tsx](../frontend/src/components/RadiologyWorkspace.tsx#L169-L175)). Backend oblicza jednorazowo komplet 5 map RGBA `512×512`, dzięki czemu:
- kliknięcie dowolnego wiersza w [FindingsMatrix.tsx](../frontend/src/components/FindingsMatrix.tsx) lub wciśnięcie klawiszy `1`–`5` natychmiast podmienia nakładkę cieplną bez kolejnych zapytań sieciowych,
- regulacja przezroczystości suwakiem (`0%–100%`), skrót `H` (ukrycie/pokazanie mapy) oraz skrót `G` (siatka 6+1 stref SVG z poprawnym oznaczeniem `P` po lewej i `L` po prawej stronie ekranu) działają w całości w przeglądarce.

### 7.3 Dwujęzyczność PL/EN, walidacja Zod i uruchamianie lokalne

- **Tłumaczenia po stronie klienta:** [LanguageContext.tsx](../frontend/src/context/LanguageContext.tsx) przechowuje wybór języka w `localStorage` pod kluczem `lunka_lang_v1` (domyślnie `pl`). Słowniki i funkcja `buildLocalizedSummary` w [i18n.ts](../frontend/src/lib/i18n.ts#L360-L418) generują spójne podsumowanie po polsku lub po angielsku z danych liczbowych oraz stref z API, więc zmiana języka `PL <-> EN` tłumaczy cały ekran (włącznie z opisem i etykietami SVG siatki stref) bez ponownego wywołania backendu.
- **Walidacja odpowiedzi API:** Moduł [api.ts](../frontend/src/lib/api.ts) parsuje wszystkie odpowiedzi z FastAPI przez schematy Zod w [schemas.ts](../frontend/src/lib/schemas.ts) i obsługuje timeouty (`5 s` dla `/health` i `/models`, `60 s` dla `/analyze`).
- **Uruchamianie i próbki demonstracyjne:** Skrypt [start_lunka.bat](../start_lunka.bat) startuje równolegle backend (`uvicorn`) i zbudowany serwer Next.js (`pnpm --dir frontend run start:standalone` poprzez [start-standalone.mjs](../frontend/scripts/start-standalone.mjs)), odpytuje `/api/v1/health` i otwiera przeglądarkę. Gotowe, zanonimizowane obrazy testowe z podziałów testowych wraz z oczekiwanymi predykcjami znajdują się w [demo_samples/README.md](../demo_samples/README.md).

---

## 8. 10 trudnych pytań na obronę i gotowe odpowiedzi

**1. Dlaczego wyniki na `gold_test_valid` (`0.872–0.875`) są wyższe niż na `internal_test` (`0.817–0.823`), mimo że model nigdy nie widział `gold_test_valid`?**  
Zbiór `train.csv` CheXpert (z którego wydzielono `internal_test_split.csv`) ma etykiety generowane automatycznym parserem NLP z opisów radiologicznych, co wprowadza szum etykietowania. Oficjalny `gold_test_valid.csv` (`N = 202`) posiada czyste etykiety ustalone konsensusem trzech certyfikowanych radiologów — brak szumu etykiet podnosi mierzone AUROC.

**2. Dlaczego na `gold_test_valid` rośnie błąd kalibracji ECE (`0.135–0.139`), skoro na `internal_test` spadł do `0.0086–0.0095`?**  
Jest to klasyczny efekt *prevalence shift*. Kalibracja Platta dopasowana na `val_split.csv` odzwierciedla rozkład częstości z kohorty treningowej (np. `Atelectasis 18,4%`, `Cardiomegaly 12,9%`). W małym zbiorze walidacyjnym Stanforda częstości te są około dwukrotnie wyższe (`37,1%` i `32,7%`), co powoduje niedoszacowanie prawdopodobieństwa bezwarunkowego bez żadnej utraty zdolności rankingowej (AUROC).

**3. Dlaczego progi decyzyjne są tak niskie (np. `7,1%` dla `Consolidation` w Swin-Tiny) zamiast klasycznych `50%`?**  
Po skalowaniu Platta prawdopodobieństwa odzwierciedlają rzeczywistą częstość bazową w zbiorze. Skoro `Consolidation` występuje tylko u ~7,6% zdjęć frontalnych, indeks Youdena J (`Sensitivity + Specificity - 1`) wyznacza próg operacyjny w okolicach ~`7–8%`. Przyjęcie progu `50%` odrzuciłoby niemal wszystkie prawdziwe przypadki dodatnie tej rzadkiej klasy.

**4. Dlaczego `Swin-Tiny` osiągnął na `internal_test` istotnie wyższe AUROC dla `Cardiomegaly` i `Edema` niż `DenseNet-121`?**  
Test DeLonga na 19 320 obrazach wykazał przewagę `Swin-Tiny` szczególnie w `Edema` (`p = 5,99e-11`) i `Cardiomegaly` (`p = 0,0184`). Są to zmiany o charakterze globalnym lub obustronnym (porównanie szerokości sylwetki serca do szerokości klatki piersiowej, symetryczne nacieki okołownękowe), gdzie mechanizm *shifted-window self-attention* lepiej łączy odległe regiony obrazu niż lokalne filtry splotowe. W `Pleural Effusion` (`p = 0,426`) i `Consolidation` (`p = 0,286`) oba podejścia są statystycznie porównywalne.

**5. Dlaczego model często wskazuje jednocześnie `Pleural Effusion` i `Atelectasis`?**  
Jest to zjawisko klinicznie poprawne: większy wysięk opłucnowy uciska sąsiedni płat dolny płuca, powodując tzw. niedodmę z ucisku (*compressive atelectasis*). Współwystępowanie obu etykiet jest częste zarówno w danych CheXpert, jak i w praktyce radiologicznej.

**6. Jak zagwarantowano brak wycieku danych pacjentów i sprawiedliwe porównanie z `TorchXRayVision`?**  
Podział 80/10/10 wykonano funkcją `MultilabelStratifiedKFold` pogrupowaną po `patient_id` (sprawdzaną automatycznie testem `verify_zero_patient_leakage` i sumami SHA-256). Ponieważ publiczne wagi `xrv_densenet121_chex` były trenowane na całym `train.csv` Stanforda, kod blokuje kalibrację i testowanie tego modelu na `val_split` i `internal_test` (`FORBIDDEN_VAL_CALIBRATION_MODELS`), porównując go z naszymi modelami wyłącznie na niezależnym `gold_test_valid`.

**7. Dlaczego podczas preprocessingu zablokowano `HorizontalFlip` i standardowe `RandomResizedCrop`?**  
Odbicie poziome zamienia strony serca i płuc (tworząc sztuczną dekstrokardię i myląc ekstrakcję stref `Right`/`Left` w Grad-CAM++). Agresywne przycinanie obcina kąty przeponowo-żebrowe, w których lokalizuje się płyn opłucnowy, wprowadzając fałszywie dodatnie etykiety na wycinkach bez widocznej patologii. Zastosowano zamiast tego proporcjonalne skalowanie z czarnym dopełnieniem (`LongestMaxSize` + `PadIfNeeded`).

**8. Co pokazuje wynik Deletion AUC (`0.4983`) dla `Swin-Tiny` i czy Grad-CAM++ jest wiarygodny?**  
Wyższy wynik Insertion AUC (`0.5869` vs `0.4653` dla maskowania losowego) dowodzi, że najważniejsze obszary mapy najszybciej odbudowują predykcję. Wyższe Deletion AUC w transformerze wynika z faktu, że globalna uwaga potrafi wnioskować z otaczającego kontekstu klatki piersiowej nawet po zamazaniu szczytowych pikseli. Decydujący test Adebayo po randomizacji ostatniego bloku transformera daje `Spearman = 0.0000`, co wyklucza artefakt prostego detektora krawędzi.

**9. Dlaczego do generowania opisu tekstowego nie użyto modelu językowego (LLM)?**  
Modele LLM mogą halucynować nieistniejące znaleziska lub formułować kategoryczne diagnozy sprzeczne z wyjściem klasyfikatora. Zastosowany `DeterministicTemplateGenerator` ([description_service.py](../backend/app/services/description_service.py)) i `buildLocalizedSummary` ([i18n.ts](../frontend/src/lib/i18n.ts)) mają pełną deterministyczność, zerową latencję (`~0,03 ms`), działają w 100% offline i ściśle odwzorowują wyłącznie 5 ocenianych klas oraz aktywne strefy Grad-CAM++.

**10. W jaki sposób backend chroni prywatność obrazów i stabilność przy jednoczesnych żądaniach?**  
Parser multipart w FastAPI utrzymuje bufory do >17 MB wyłącznie w pamięci operacyjnej (`spool_max_size`), obraz nie jest zapisywany na dysku, a dostęp do haków Grad-CAM++ danego modelu jest chroniony przez `asyncio.Lock` i ograniczoną pulę wątków `ThreadPoolExecutor(max_workers=2)` w [model_registry.py](../backend/app/services/model_registry.py). Nawet przy przerwaniu połączenia lub przekroczeniu timeoutu 30 s blokada zwalnia się dopiero po bezpiecznym zakończeniu obliczeń w wątku PyTorch.
