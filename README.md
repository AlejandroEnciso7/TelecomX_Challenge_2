# TelecomX_Challenge_2
Second part of the Telecom X challenge for the Oracle Course in Data Science

## Index 📋

1. Project description.
2. How to access the project.
3. Project steps.
4. Data description.
5. Results and conclusions.
6. Implemented technologies.
7. Special thanks.
8. Credits.

## 1. Project description 📚

* The current project developed multiple Machine Learning models with the objective of identify clients at risk of churning, and therefore cancel their services with a telecommunications provider using the model with the best accuracy. 
* Transformations were applied to the data so that they could fit the requirements of each algorithm, taking into account, scaling, oversampling/undersampling and the multicollinearity between variables.
* Multiple models were made in order to optimize the hiperparameters selection an the compare them with each other. The final criteria priorized the 'Recall' metrich with the purpose of minimize the false negatives (leaving clients that are not detected), without compromising the Precision, in order to retain the succeses in terms of how to retain campaigns in terms of cost.
* Finally, a simulation environment was made in order to create syntethic data in order to better validate the model.


## How to access the project 📂

There's two way to gain access to the project:

1. Clone the repository using command lines. just pick the directory where you want to clone the project and then use the following command:
   `git clone https://github.com/AlejandroEnciso7/TelecomX_Challenge_2`

2. Download the zip directly from https://github.com/AlejandroEnciso7/TelecomX_Challenge_2


## 3. Project steps 📝

1. Project description.
2. Settings and libraries used:
   - Import of libraries.
   - Paths.
   - Settings.
   - Functions.
3. Data processing:
   - Encoding of categorical variables.
   - Data normalization.
   - Variable correlation.
   - Multicollinearity analysis.
4. Data modeling:
   - Train Test split.
   - Scaling of numerical variables.
   - Dataset balancing.
   - Baseline Model - Decision Tree Classifier.
   - Random Forest Classifier.
   - Logistic Regression.
   - K-Nearest Neighbors.
   - XGBoost Classifier.
   - Support Vector Machine.
6. Evaluation of the Best Models:
   - General metrics.
   - Underfitting and Overfitting.
   - Confusion matrix.
   - Importancies and coefficients.
7. Champion Model.
8. Testing of the pipeline:
   - Syntethic data created.
   - Final test.

## 4. Data description 📊

The database used coms from the previous stage of the project(Keep in mind the data is in Spanish), which can be obtained from the following link:

<a href="https://github.com/AlejandroEnciso7/TelecomX_Challenge/tree/main">TelecomX_Challenge</a>

### Variables

| Variable           | Tipo       | Descripción breve                         | Valores originales                             | Preprocesado          |
| ------------------ | ---------- | ----------------------------------------- | ---------------------------------------------- | --------------------- |
| `customerID`       | Categórica | Identificador único del cliente           | String                                         | -                     |
| `Gender`           | Categórica | Género del cliente                        | `'Male'`, `'Female'`                           | One-hot-encoding      |
| `SeniorCitizen`    | Categórica | Indica si el cliente es mayor de 65 años  | `0`, `1`                                       | One-hot-encoding      |
| `Partner`          | Categórica | Si el cliente tiene pareja                | `'Yes'`, `'No'`                                | One-hot-encoding      |
| `Dependents`       | Categórica | Si el cliente tiene personas a cargo      | `'Yes'`, `'No'`                                | One-hot-encoding      |
| `PhoneService`     | Categórica | Si tiene servicio telefónico              | `'Yes'`, `'No'`                                | One-hot-encoding      |
| `MultipleLines`    | Categórica | Si tiene múltiples líneas telefónicas     | `'Yes'`, `'No'`,                               | One-hot-encoding      |
| `InternetService`  | Categórica | Tipo de conexión a internet               | `'DSL'`, `'Fiber optic'`, `'No'`               | One-hot-encoding      |
| `OnlineSecurity`   | Categórica | Seguridad en línea                        | `'Yes'`, `'No'`,                               | One-hot-encoding      |
| `OnlineBackup`     | Categórica | Respaldo en línea                         | `'Yes'`, `'No'`,                               | One-hot-encoding      |
| `DeviceProtection` | Categórica | Protección de dispositivo                 | `'Yes'`, `'No'`,                               | One-hot-encoding      |
| `TechSupport`      | Categórica | Soporte técnico                           | `'Yes'`, `'No'`,                               | One-hot-encoding      |
| `StreamingTV`      | Categórica | TV en streaming                           | `'Yes'`, `'No'`,                               | One-hot-encoding      |
| `StreamingMovies`  | Categórica | Películas en streaming                    | `'Yes'`, `'No'`,                               | One-hot-encoding      |
| `Contract`         | Categórica | Tipo de contrato                          | `'Month-to-month'`, `'One year'`, `'Two year'` | One-hot-encoding      |
| `PaperlessBilling` | Categórica | Si el cliente usa facturación electrónica | `'Yes'`, `'No'`                                | One-hot-encoding      |
| `PaymentMethod`    | Categórica | Método de pago                            | 4 categorías                                   | One-hot-encoding      |
| `Tenure`           | Numérica   | Antigüedad en meses                       | int, `0` a `72`                                | Igual/Escalado        |
| `ChargesMonthly`   | Numérica   | Costo mensual del servicio                | float                                          | Igual/Escalado        |
| `ChargesTotal`     | Numérica   | Costo total acumulado del cliente         | float                                          | Igual/Escalado        |
| `ChargesDaily`     | Numérica   | Estimación diaria del costo del cliente   | float (`Charges.Monthly/30`)                   | Descartada            |
| `Churn`            | Categórica | Si el cliente abandonó la empresa         | `'Yes'`, `'No'`                                | Label Encoding        |

### Balancing the classes.

Due to the inbalance in the main variable 'Churn', an undersampling was made with the help of the NearMiss algorithm. This was made with the idea that it would be better to use real data, even though Oversampling and the creation of artifical data could be possible, it would mean that the syntethic data would correspond to non-existent clients.

The undersampling ended up as a Dataframe of 3362 entries used for training, while maintaining the original data distribution for model evaluation with a total of 1073 entries: 72.3% categorized as 'Churn=0' and the remaining 27.1% as 'Churn=1'

Nevertheless, for the final simulation, syntethic data was made using the SMOTENC technique in order to test if the model was predicting correctly instead of memorizing the results of the data it was trained with.


### Coding and re-escaling of data

Due to the requirements of each Machine Learning algorithm, the dataset was transformed for each particular one:

* For tree models: `Random Forest Classifier` and `XGBoost Classifier`
  - Coding `One-hot`, discarding binary variables through the parameter `drop='if_binary'`.
  - Numerical variables: `Tenure`, `ChargesMonthly` and `ChargesTotal` were not scaled since these are not affected by the scale of other data due to their tree based nature.

* Para linear models: `Logistic Regression` and `Support Vector Machine (kernel = 'linear')`
  - Coding `One-hot` for categorical variables with the parameter `drop='first'` getting rid of the first category of each variable in order to avoid multicollinearity tothe model. 
  - Numerical variables: these were scaled using `Robust Scaler` due to the lack of atypical values using median and IQR.
  - Dataset: `X_linear`

* For distance based models: `K-Nearest Neighbors Classifier`
  - Coding `One-hot` using the parameter `drop='if_binary'`, due to this model benefits from having more variables while calculating the distance between entries.
  - Numerical variables: these were scaled using `Robust Scaler` since the model is sensible to data scaling..
  - Dataset: `X_scaled`
 
* Churn variable was passed through the `Label Encoder`, transforming it in:
  - `'Yes'` -> `1`
  - `'No'` -> `0`


## 5. Results and conclusions ✍️

### Models

After the evaluation of the models, a champion model was selected, which then was used in a simulation of a real life case.
These were saved and loaded as `Best {familia algoritmo}`:

| Model                        | Dataset                      | Accuracy | Precision | Recall | F1-score | AUC    | Umbral |
|------------------------------|------------------------------|----------|-----------|--------|----------|--------|--------|
| Best Random Forest           | X                            | 0.7698   | 0.5654    | 0.7273 | 0.6362   | 0.8326 | 0.5    |
| Best Logistic Regression     | X_linear[selected_features]  | 0.7633   | 0.5657    | 0.6229 | 0.5929   | 0.8137 | 0.5    |
| Best K-Nearest Neighbors     | X_linear                     | 0.7251   | 0.5027    | 0.6364 | 0.5617   | 0.7513 | 0.5    |
| Best XGBoost Classifier      | X                            | 0.7568   | 0.5464    | 0.7138 | 0.6190   | 0.8188 | 0.5    |
| Best Support Vector Machine  | X_linear                     | 0.7540   | 0.5563    | 0.5488 | 0.5525   | 0.8073 | 0.5    |

Which tried to  bring the Recall metric to a minimum value of 0.85 after modifying the model threshold:

| Model                        | Dataset                      | Accuracy | Precision | Recall | F1-score | AUC    | Umbral |
|------------------------------|------------------------------|----------|-----------|--------|----------|--------|--------|
| Best Random Forest           | X                            | 0.7148   | 0.4914    | 0.8620 | 0.6259   | 0.8326 | 0.39   |
| Best Logistic Regression     | X_linear[selected_features]  | 0.6747   | 0.4539    | 0.8620 | 0.5947   | 0.8137 | 0.39   |
| Best XGBoost Classifier      | X                            | 0.6925   | 0.4695    | 0.8552 | 0.6062   | 0.8188 | 0.38   |
| Best Support Vector Machine  | X_linear                     | 0.6785   | 0.4571    | 0.8620 | 0.5974   | 0.8073 | 0.38   |


After the evaluation the `Best Random Forest` model was chosed as the Champion Model for implementation.

The top 10 variables determined by the model `Best Random Forest` are:
- Tenure: 20.18%
- ChargesTotal: 19.54%
- ChargesMonthly: 12.77%
- Contract_Month-to-month: 6.18%
- PaymentMethod_Electronic_check: 3.70%
- TechSupport_Yes: 3.61%
- Contract_Two_year: 2.79%
- InternetService_Fiber_optic: 2.71%
- OnlineSecurity_Yes: 2.61%
- Paperlessbilling_Yes: 2.49%


### Testing the pipeline

Finally, a simulation was developed in order to test the model with new data. The new data was generated using the `SMOTENC` technique, using a sample that respect the original distribution of the data.
Then, it returns a JSON file with raw data in order to create predictions.

These have two possible ways that be used for:

* `mode='production'`: returns the JSON file with `CustomerID`, `Probabilidad Churn` y `Churn` *(Label: if the probability of churn is >= 0.39, Churn = 1, if the probability of churn is < 0.39, Churn = 0)*
* `mode='monitor'`: returns the JSON file with a date and hour field from the last time the model was run. It has the following metrics: `Accuracy`, `Precision`, `Recall` and `F1-score`, for the decision threshold by default and the modified threshold.
  

## 6. Implemented technologies 🛠️

- Python.
- Numpy.
- Pandas.
- Matplotlib.
- Seaborn.
- Scikit-learn.
- Imbalanced-learn.
- Xgboost.
- Jyputer notebook.
- Git and Github.

## 7. Special thanks 🤝

Special thanks to Oracle and Alura LATAM for the materials and lessons needed for the realization of this project that empowers people in LATAM to learn and develop their skills.


## 8. Credits 👷

**| Alejandro Enciso |**

📫 Contacto: alejandroenciso6@gmail.com | 💻[LinkedIn](https://www.linkedin.com/in/alejandro-enciso-)
