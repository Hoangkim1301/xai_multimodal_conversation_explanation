# Upload checklist (14 benchmark models)

Catalog name = folder name. Enter the values exactly; do not edit descriptions.

## 1. adult-income  (tabular)
- File: `benchmark_models/tabular/adult-income/model.pkl` ; training data: `training.csv`
- Name: `adult-income`
- Algorithm: HistGradientBoostingClassifier (scikit-learn, default hyperparameters, random_state=0); numeric features passed through, categorical features one-hot encoded
- Description: Predicts whether a person's annual income is above $50K from US census attributes such as age, education, occupation and weekly hours worked. The data is the UCI Adult extract, combining adult.data and adult.test.
- Training notes: Full dataset: 48842 rows, 14 input features. Split: 80/20 stratified on the target, random_state=0: 39073 training rows, 9769 held-out rows. Held-out test accuracy: 0.8785 (training accuracy 0.8840). Majority-class baseline on the same held-out rows: 0.7607 (always predicting '<=50K'). model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model. training.csv: 5000 rows, stratified sample of 5000 rows drawn from the training split. Environment: scikit-learn 1.8.0, pandas 3.0.3. adult.data (32561 rows) and adult.test (16281 rows) were concatenated; the test file's header line and the trailing periods on its labels were removed. Missing values ('?') are imputed inside the pipeline (median for numeric, most frequent value for categorical). Cells missing per column: workclass (2799), occupation (2809), native_country (857). No columns were dropped.
- Dataset: Adult (Census Income), UCI ID 2 (CC BY 4.0)
- Classes: <=50K, >50K
- Features: age, workclass, fnlwgt, education, education_num, marital_status, occupation, relationship, race, sex, capital_gain, capital_loss, hours_per_week, native_country

## 2. ai4i-maintenance  (tabular)
- File: `benchmark_models/tabular/ai4i-maintenance/model.pkl` ; training data: `training.csv`
- Name: `ai4i-maintenance`
- Algorithm: RandomForestClassifier (scikit-learn, 100 trees, random_state=0); product type one-hot encoded, numeric features passed through
- Description: Predicts whether an industrial machine fails from its product type and operating readings (air and process temperature, rotational speed, torque and tool wear). The AI4I 2020 dataset is synthetic and has 10000 rows.
- Training notes: Full dataset: 10000 rows, 6 input features. Split: 80/20 stratified on the target, random_state=0: 8000 training rows, 2000 held-out rows. Held-out test accuracy: 0.9790 (training accuracy 1.0000). Majority-class baseline on the same held-out rows: 0.9660 (always predicting 'no_failure'). model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model. training.csv: 5000 rows, stratified sample of 5000 rows drawn from the training split. Environment: scikit-learn 1.8.0, pandas 3.0.3. Dropped UDI and Product ID (row number and product identifier). Dropped the failure-mode columns TWF, HDF, PWF, OSF and RNF because they are label leakage for 'Machine failure'. Target 'Machine failure' (0/1) was mapped to no_failure/failure. No missing values.
- Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI ID 601 (CC BY 4.0)
- Classes: failure, no_failure
- Features: type, air_temperature_k, process_temperature_k, rotational_speed_rpm, torque_nm, tool_wear_min

## 3. bank-marketing  (tabular)
- File: `benchmark_models/tabular/bank-marketing/model.pkl` ; training data: `training.csv`
- Name: `bank-marketing`
- Algorithm: LogisticRegression (scikit-learn, max_iter=1000); numeric features median-imputed and standardized, categorical features one-hot encoded
- Description: Predicts whether a bank client will subscribe to a term deposit from client attributes and the history of contacts in a Portuguese bank's direct phone marketing campaigns. The bank-full.csv file has 45211 rows.
- Training notes: Full dataset: 45211 rows, 16 input features. Split: 80/20 stratified on the target, random_state=0: 36168 training rows, 9043 held-out rows. Held-out test accuracy: 0.9424 (training accuracy 0.9417). Majority-class baseline on the same held-out rows: 0.8830 (always predicting 'no'). model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model. training.csv: 5000 rows, stratified sample of 5000 rows drawn from the training split. Environment: scikit-learn 1.8.0, pandas 3.0.3. Dropped column 'duration' (length of the last call in seconds). It is only known after the call has ended, so it is not available for a prospective prediction; this is a modelling decision of this benchmark, not a UCI recommendation. The value 'unknown' in job, education, contact and poutcome is kept as its own category. pdays = -1 means the client was not contacted in a previous campaign; kept as given.
- Dataset: Bank Marketing (bank-full.csv), UCI ID 222 (CC BY 4.0)
- Classes: no, yes
- Features: age, job, marital, education, default, balance, housing, loan, contact, day, month, campaign, pdays, previous, poutcome, customer_reference

## 4. breast-cancer-wisconsin  (tabular)
- File: `benchmark_models/tabular/breast-cancer-wisconsin/model.pkl` ; training data: `training.csv`
- Name: `breast-cancer-wisconsin`
- Algorithm: SVC (scikit-learn, RBF kernel, probability=True, random_state=0) on standardized numeric features
- Description: Classifies breast masses as malignant or benign from ten cell-nucleus measurements, each given as mean, standard error and worst value (30 features). The data comes from digitized images of fine needle aspirates and has 569 rows.
- Training notes: Full dataset: 569 rows, 30 input features. Split: 80/20 stratified on the target, random_state=0: 455 training rows, 114 held-out rows. Held-out test accuracy: 0.9561 (training accuracy 0.9868). Majority-class baseline on the same held-out rows: 0.6316 (always predicting 'benign'). model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model. training.csv: 455 rows, all training-split rows (the training split has fewer than 5000 rows). Environment: scikit-learn 1.8.0, pandas 3.0.3. Dropped column 'id' (patient/sample identifier). Diagnosis M/B was mapped to malignant/benign. No missing values.
- Dataset: Breast Cancer Wisconsin (Diagnostic), UCI ID 17 (CC BY 4.0)
- Classes: benign, malignant
- Features: mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness, mean_compactness, mean_concavity, mean_concave_points, mean_symmetry, mean_fractal_dimension, se_radius, se_texture, se_perimeter, se_area, se_smoothness, se_compactness, se_concavity, se_concave_points, se_symmetry, se_fractal_dimension, worst_radius, worst_texture, worst_perimeter, worst_area, worst_smoothness, worst_compactness, worst_concavity, worst_concave_points, worst_symmetry, worst_fractal_dimension

## 5. car-evaluation  (tabular)
- File: `benchmark_models/tabular/car-evaluation/model.pkl` ; training data: `training.csv`
- Name: `car-evaluation`
- Algorithm: MultinomialNB (scikit-learn, default alpha=1.0) on one-hot encoded categorical features
- Description: Classifies car acceptability as unacc, acc, good or vgood from six categorical attributes such as buying price, safety and luggage-boot size. The data was derived from a hierarchical decision model and has 1728 rows, one per combination of attribute values.
- Training notes: Full dataset: 1728 rows, 6 input features. Split: 80/20 stratified on the target, random_state=0: 1382 training rows, 346 held-out rows. Held-out test accuracy: 0.8526 (training accuracy 0.8792). Majority-class baseline on the same held-out rows: 0.6994 (always predicting 'unacc'). model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model. training.csv: 1382 rows, all training-split rows (the training split has fewer than 5000 rows). Environment: scikit-learn 1.8.0, pandas 3.0.3. All six attributes are categorical; their values are kept as strings (for example doors '5more' and persons 'more'). No missing values. No columns were dropped.
- Dataset: Car Evaluation, UCI ID 19 (CC BY 4.0)
- Classes: unacc, acc, good, vgood
- Features: buying, maint, doors, persons, lug_boot, safety

## 6. palmer-penguins  (tabular)
- File: `benchmark_models/tabular/palmer-penguins/model.pkl` ; training data: `training.csv`
- Name: `palmer-penguins`
- Algorithm: KNeighborsClassifier (scikit-learn, k=5); numeric features median-imputed and standardized, categorical features one-hot encoded
- Description: Classifies penguin species (Adelie, Chinstrap or Gentoo) from island, bill and flipper measurements, body mass and sex. The Palmer Penguins dataset has 344 rows, and some measurements or sex values are missing.
- Training notes: Full dataset: 344 rows, 6 input features. Split: 80/20 stratified on the target, random_state=0: 275 training rows, 69 held-out rows. Held-out test accuracy: 0.9855 (training accuracy 0.9964). Majority-class baseline on the same held-out rows: 0.4348 (always predicting 'Chinstrap'). model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model. training.csv: 275 rows, all training-split rows (the training split has fewer than 5000 rows). Environment: scikit-learn 1.8.0, pandas 3.0.3. Dropped column 'year' (collection year of the observation, not a physical measurement). Rows with at least one missing value: 11. Missing values are imputed inside the pipeline (median for numeric, most frequent for categorical); no rows were removed.
- Dataset: Palmer Penguins (penguins.csv), palmerpenguins repository (CC0 1.0 Universal)
- Classes: Adelie, Chinstrap, Gentoo
- Features: island, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g, sex

## 7. steel-plates  (tabular)
- File: `benchmark_models/tabular/steel-plates/model.pkl` ; training data: `training.csv`
- Name: `steel-plates`
- Algorithm: MLPClassifier (scikit-learn, one hidden layer of 100 units, max_iter=1000, random_state=0) on standardized numeric features
- Description: Classifies the type of surface fault on a steel plate (seven classes) from 27 numeric measurements of the fault region. The seven fault indicator columns were merged into one label; each of the 1941 rows has exactly one fault type.
- Training notes: Full dataset: 1941 rows, 27 input features. Split: 80/20 stratified on the target, random_state=0: 1552 training rows, 389 held-out rows. Held-out test accuracy: 0.7763 (training accuracy 0.9974). Majority-class baseline on the same held-out rows: 0.3470 (always predicting 'Other_Faults'). model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model. training.csv: 1552 rows, all training-split rows (the training split has fewer than 5000 rows). Environment: scikit-learn 1.8.0, pandas 3.0.3. Target: the seven indicator columns Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps and Other_Faults (spelled as in the UCI file) were merged into one 7-class label. Column order was checked against the data: log_of_areas equals log10(pixels_areas) on every row. type_of_steel_a300 and type_of_steel_a400 are 0/1 indicator columns kept as numeric. No missing values. No columns were dropped.
- Dataset: Steel Plates Faults, UCI ID 198 (CC BY 4.0)
- Classes: Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults
- Features: x_minimum, x_maximum, y_minimum, y_maximum, pixels_areas, x_perimeter, y_perimeter, sum_of_luminosity, minimum_of_luminosity, maximum_of_luminosity, length_of_conveyer, type_of_steel_a300, type_of_steel_a400, steel_plate_thickness, edges_index, empty_index, square_index, outside_x_index, edges_x_index, edges_y_index, outside_global_index, log_of_areas, log_x_index, log_y_index, orientation_index, luminosity_index, sigmoid_of_areas

## 8. banking77  (text)
- File: `benchmark_models/text/banking77/model.pkl` ; training data: `training.csv`
- Name: `banking77`
- Algorithm: TfidfVectorizer (word 1-2 grams) + CalibratedClassifierCV(LinearSVC, cv=3)
- Description: A TF-IDF linear SVM with sigmoid probability calibration (3-fold) that assigns one of 77 banking intents to English online-banking customer queries. The calibration step provides predict_proba for the SVM scores.
- Training notes: Held-out accuracy 0.846 on a stratified 80/20 split of training.csv (random_state=0, 1000 test rows). The saved model is refit on all 5000 training rows.
- Dataset: BANKING77 (PolyAI/banking77, train split) (cc-by-4.0)
- Classes: Refund_not_showing_up, activate_my_card, age_limit, apple_pay_or_google_pay, atm_support, automatic_top_up, balance_not_updated_after_bank_transfer, balance_not_updated_after_cheque_or_cash_deposit, beneficiary_not_allowed, cancel_transfer, card_about_to_expire, card_acceptance, card_arrival, card_delivery_estimate, card_linking, card_not_working, card_payment_fee_charged, card_payment_not_recognised, card_payment_wrong_exchange_rate, card_swallowed, cash_withdrawal_charge, cash_withdrawal_not_recognised, change_pin, compromised_card, contactless_not_working, country_support, declined_card_payment, declined_cash_withdrawal, declined_transfer, direct_debit_payment_not_recognised, disposable_card_limits, edit_personal_details, exchange_charge, exchange_rate, exchange_via_app, extra_charge_on_statement, failed_transfer, fiat_currency_support, get_disposable_virtual_card, get_physical_card, getting_spare_card, getting_virtual_card, lost_or_stolen_card, lost_or_stolen_phone, order_physical_card, passcode_forgotten, pending_card_payment, pending_cash_withdrawal, pending_top_up, pending_transfer, pin_blocked, receiving_money, request_refund, reverted_card_payment?, supported_cards_and_currencies, terminate_account, top_up_by_bank_transfer_charge, top_up_by_card_charge, top_up_by_cash_or_cheque, top_up_failed, top_up_limits, top_up_reverted, topping_up_by_card, transaction_charged_twice, transfer_fee_charged, transfer_into_account, transfer_not_received_by_recipient, transfer_timing, unable_to_verify_identity, verify_my_identity, verify_source_of_funds, verify_top_up, virtual_card_not_working, visa_or_mastercard, why_verify_identity, wrong_amount_of_cash_received, wrong_exchange_rate_for_cash_withdrawal

## 9. emotion  (text)
- File: `benchmark_models/text/emotion/model.pkl` ; training data: `training.csv`
- Name: `emotion`
- Algorithm: TfidfVectorizer (word 1-2 grams) + LogisticRegression
- Description: A TF-IDF logistic regression that assigns one of six emotions (sadness, joy, love, anger, fear, surprise) to short English Twitter messages. Labels are mapped from the dataset's integer ids using the id order on the dataset card.
- Training notes: Held-out accuracy 0.661 on a stratified 80/20 split of training.csv (random_state=0, 1000 test rows). The saved model is refit on all 5000 training rows.
- Dataset: Emotion (dair-ai/emotion, train split) (other (as stated on the dataset card))
- Classes: anger, fear, joy, love, sadness, surprise

## 10. financial-phrasebank  (text)
- File: `benchmark_models/text/financial-phrasebank/model.pkl` ; training data: `training.csv`
- Name: `financial-phrasebank`
- Algorithm: CountVectorizer (word 1-2 grams) + MultinomialNB
- Description: A multinomial Naive Bayes model over word unigram and bigram counts that labels English financial news sentences as positive, negative or neutral. Training uses the sentences_allagree subset of Financial PhraseBank, where all annotators agreed.
- Training notes: Held-out accuracy 0.874 on a stratified 80/20 split of training.csv (random_state=0, 453 test rows). The saved model is refit on all 2264 training rows.
- Dataset: Financial PhraseBank (config sentences_allagree) (cc-by-nc-sa-3.0)
- Classes: negative, neutral, positive

## 11. bloodmnist  (image)
- File: `benchmark_models/image/bloodmnist/model.pt` ; no training CSV (image model)
- Name: `bloodmnist`
- Algorithm: CNN
- Description: A small three-block CNN that classifies 28x28 RGB microscopy images of blood cells into 8 classes from the BloodMNIST benchmark. Trained on the official train split and evaluated on the official test split.
- Training notes: Trained from scratch on CPU (8 torch threads, seed 20260915). Split: official MedMNIST train/val/test. Train images: 11959. Held-out test accuracy after 15 epochs (final epoch, no checkpoint selection): 96.55% on 3421 test images. Validation accuracy: 96.67% on 1712 images. Optimizer AdamW (lr 0.003, weight decay 5e-4), OneCycle schedule, batch 256, no data augmentation, dropout 0.3 before the linear head. Inputs are letterboxed to 28x28 (pad 0) and normalized with the declared mean/std; the TorchScript model takes the normalized NCHW tensor.
- Dataset: BloodMNIST (MedMNIST+, 28x28 RGB) (CC BY 4.0)
- Classes: basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil, platelet
- image_preprocessing: `{"size": [28, 28], "color_mode": "rgb", "resize_mode": "letterbox", "pad_value": 0.0, "normalize_mean": [0.7943, 0.6597, 0.6962], "normalize_std": [0.2156, 0.2416, 0.1179]}`

## 12. clothing-small  (image)
- File: `benchmark_models/image/clothing-small/model.pt` ; no training CSV (image model)
- Name: `clothing-small`
- Algorithm: CNN
- Description: A small three-block CNN that classifies photographs of clothing items into 10 categories (dress, hat, longsleeve, outwear, pants, shirt, shoes, shorts, skirt, t-shirt). Images are letterboxed to 48x48.
- Training notes: Trained from scratch on CPU (8 torch threads, seed 20260915). Split: official train/validation/test folders. Train images: 3068. Held-out test accuracy after 30 epochs (final epoch, no checkpoint selection): 72.04% on 372 test images. Validation accuracy: 80.94% on 341 images. Optimizer AdamW (lr 0.003, weight decay 5e-4), OneCycle schedule, batch 128, no data augmentation, dropout 0.3 before the linear head. Inputs are letterboxed to 48x48 (pad 0) and normalized with the declared mean/std; the TorchScript model takes the normalized NCHW tensor.
- Dataset: Clothing Dataset Small (alexeygrigorev) (CC0 1.0)
- Classes: dress, hat, longsleeve, outwear, pants, shirt, shoes, shorts, skirt, t-shirt
- image_preprocessing: `{"size": [48, 48], "color_mode": "rgb", "resize_mode": "letterbox", "pad_value": 0.0, "normalize_mean": [0.4126, 0.3526, 0.3382], "normalize_std": [0.3172, 0.2905, 0.2777]}`

## 13. eurosat-rgb  (image)
- File: `benchmark_models/image/eurosat-rgb/model.pt` ; no training CSV (image model)
- Name: `eurosat-rgb`
- Algorithm: CNN
- Description: A small three-block CNN that classifies Sentinel-2 RGB satellite image patches into 10 land-use and land-cover classes. The 64x64 native patches are downscaled to 32x32.
- Training notes: Trained from scratch on CPU (8 torch threads, seed 20260915). Split: stratified 80/20 split of the 27,000 labeled images (seed). Train images: 21600. Held-out test accuracy after 10 epochs (final epoch, no checkpoint selection): 94.56% on 5400 test images. Optimizer AdamW (lr 0.003, weight decay 5e-4), OneCycle schedule, batch 256, no data augmentation, dropout 0.3 before the linear head. Inputs are letterboxed to 32x32 (pad 0) and normalized with the declared mean/std; the TorchScript model takes the normalized NCHW tensor.
- Dataset: EuroSAT RGB (Sentinel-2, 64x64 native) (MIT)
- Classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake
- image_preprocessing: `{"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox", "pad_value": 0.0, "normalize_mean": [0.345, 0.3809, 0.4084], "normalize_std": [0.1976, 0.1314, 0.1098]}`

## 14. gtsrb  (image)
- File: `benchmark_models/image/gtsrb/model.pt` ; no training CSV (image model)
- Name: `gtsrb`
- Algorithm: CNN
- Description: A small three-block CNN that classifies whole German traffic-sign frames into 43 classes. Frames are letterboxed to 32x32 without cropping to the sign region, which matches how uploaded images are preprocessed by the application.
- Training notes: Trained from scratch on CPU (8 torch threads, seed 20260915). Split: official torchvision train/test split (no validation split used). Train images: 26640. Held-out test accuracy after 12 epochs (final epoch, no checkpoint selection): 88.08% on 12630 test images. Optimizer AdamW (lr 0.003, weight decay 5e-4), OneCycle schedule, batch 256, no data augmentation, dropout 0.3 before the linear head. Inputs are letterboxed to 32x32 (pad 0) and normalized with the declared mean/std; the TorchScript model takes the normalized NCHW tensor.
- Dataset: GTSRB (German Traffic Sign Recognition Benchmark) (research use; no license file in the torchvision archive (verify upstream))
- Classes: speed limit 20 km/h, speed limit 30 km/h, speed limit 50 km/h, speed limit 60 km/h, speed limit 70 km/h, speed limit 80 km/h, end of speed limit 80 km/h, speed limit 100 km/h, speed limit 120 km/h, no passing, no passing for vehicles over 3.5 t, right-of-way at next intersection, priority road, yield, stop, no vehicles, vehicles over 3.5 t prohibited, no entry, general caution, dangerous curve left, dangerous curve right, double curve, bumpy road, slippery road, road narrows on the right, road work, traffic signals, pedestrians, children crossing, bicycles crossing, beware of ice or snow, wild animals crossing, end of all speed and passing limits, turn right ahead, turn left ahead, ahead only, go straight or right, go straight or left, keep right, keep left, roundabout mandatory, end of no passing, end of no passing for vehicles over 3.5 t
- image_preprocessing: `{"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox", "pad_value": 0.0, "normalize_mean": [0.3246, 0.2971, 0.3058], "normalize_std": [0.2763, 0.2625, 0.2682]}`
