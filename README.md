# Predicting medical insurance charges with linear regression

I wanted to see how far I could get with linear regression by changing the inputs. On the same 268 test records, two feature changes brought the average absolute error down from **$4,177 to $3,068**. The biggest misses were still in one direction. The model underestimated every case where the error exceeded $10,000.

[Analysis notebook](notebooks/insurance_analysis.ipynb) · [Training script](train_model.py) · [Streamlit app](app.py)

## Problem statement

Given a person's age, sex, BMI, number of children, smoking status and region, how closely can I estimate their recorded medical charges? I also wanted to know whether the model would make smaller errors if I let the relationship between BMI and charges vary by smoking status.

The target is the `charges` column in the [insurance dataset from Machine Learning with R](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/ff933238d9c30da179b7e3ad4b6ca938d67efc53/insurance.csv). The file has 1,338 rows, no missing values and one duplicate. After removing the duplicate, I used 1,069 rows for training and held out 268 for testing.

## What I did

I plotted charges against age and BMI and colored the points by smoking status. The BMI plot made me question one assumption in my first model. With a separate yes/no smoking indicator, the model adds the same dollar amount for smoking at every BMI.

I fitted two ordinary least squares models in scikit-learn using the same 80/20 split and random seed of 42. I encoded smoking as 0 or 1 and fitted the one-hot encoder for sex and region on the training data.

- **Baseline** used the six original inputs.
- **Enhanced model** added age squared so the relationship with age could curve. I also replaced the smoking indicator with `BMI × smoker`. This lets the two groups have different BMI slopes, though it forces them to share an intercept.

Both models are linear in their coefficients. The extra flexibility comes from the features I pass to the regression.

## Results on the test set

| Model | Mean absolute error | Root mean squared error | R² |
| --- | ---: | ---: | ---: |
| Baseline | $4,177 | $5,956 | 0.807 |
| Enhanced | $3,068 | $4,811 | 0.874 |

I used mean absolute error as my main measure because it tells me how far off a prediction was in dollars. The average miss fell by **$1,109 (26.5%)**.

The median absolute error was $1,760. Looking at the residuals helped explain why the average was so much higher. In 16 of the 268 test cases, actual charges exceeded the prediction by more than $10,000. No overestimate was that large.

I changed both features together, so this comparison can't isolate how much each one helped. My next experiment would test them separately across multiple splits and include a version that keeps the smoking indicator alongside the interaction.

## Try the estimator

![Streamlit estimator with profile inputs and a comparison against the dataset median and mean](docs/app.png)

Enter your height and weight in US or metric units. The app calculates BMI before passing your profile to the fitted pipeline. Try changing smoking status at two different weights to see how the gap between estimates changes. The comparison bars use the full dataset for context.

These estimates describe patterns in this sample. They aren't insurance quotes or evidence of what would happen to an individual's costs after a lifestyle change.

### Run locally

I tested this with Python 3.13. From the project folder, run these commands in a virtual environment.

```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

The training script reads `data/insurance 3.csv` if present. Otherwise it loads the same data from the pinned public source above. It prints both sets of metrics and saves the enhanced pipeline to `models/enhanced.joblib`.

Run `python -m unittest discover -s tests` to check the engineered features, test scores and two example predictions. To run the notebook in a local Jupyter environment, install `requirements-notebook.txt`. The notebook also works with an uploaded `insurance 3.csv` in Colab.

### Run on Streamlit Community Cloud

Deploy `app.py` from the `main` branch with Python 3.13. On the first run of a server process, the app trains the model from the pinned public CSV if a saved model is unavailable. It keeps the fitted pipeline in memory for subsequent predictions.

