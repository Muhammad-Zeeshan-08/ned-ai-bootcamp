# Chapter 11 · Can our model answer tomorrow’s visitors?

A student trained the Chapter 10 pipeline on Friday and closed the laptop. On Saturday a visitor enters a 1,050 sq ft flat in Clifton. What needs to survive from Friday for the app to work?

Start in the [interactive playground](../../../playground/ml/index.html#inference). The seven steps run offline. The Joblib animation simulates a restart, and the API examples replay recorded responses. Below you’ll create the file and send real requests.

## 1 · Follow one prediction across two Python sessions

Complete the [Week 3 setup](../../README.md#set-up-once). If you already have the environment, activate it and refresh the packages from the repository root.

```bash
python -m pip install -r week3/requirements.txt
cd week3/day2/11_model_inference
python 01_train_and_save.py
```

**Training** means learning from examples with answers. In [housing.py](housing.py), `fit(X, y)` gets the size and area in X and the known prices in y. Our nearest-neighbour model remembers the prepared examples and their prices. Other models might learn a line or a tree.

**Inference** means using what was learned to answer a new question. In [01_train_and_save.py](01_train_and_save.py), `predict(home)` receives a listing without its price. Follow the numbers.

1. Subtract 800 from 1,050 and divide by the training range of 600. The scaled size is about 0.417.
2. The two area columns are Clifton and Gulshan in that order. Clifton becomes `[1, 0]`.
3. The model receives `[0.417, 1, 0]`. The closest sale is a 1,000 sq ft Clifton flat at **PKR 25 million**.

Saving only `pipeline["price"]` leaves you with a model expecting three numbers. Visitors have two fields, one containing text. Even if you supply three numbers, swapping the area flags changes their meaning. Save the entire fitted pipeline so the fill values, scale, column order and model travel together.

```python
# Inside script 01, write the fitted pipeline to disk.
joblib.dump(pipeline, ARTIFACTS / "practice.joblib")
```

After script 01 exits, its working memory is gone. Run the second script in a new Python process.

```bash
python 02_load_and_predict.py
```

Read [02_load_and_predict.py](02_load_and_predict.py). Find these two operations.

```python
# Restore our own saved object once.
pipeline = joblib.load(path)
# Apply its rules to both visitors in one call.
prices = pipeline.predict(homes)
```

Expect **25** for Clifton and **20** for Gulshan, in millions of PKR. Change the first size to 1,400 and rerun only script 02. Can you explain why the estimate becomes 33? The nearest Clifton example changed. No training CSV was opened.

Only load Joblib files you created or trust. Loading can execute code. Keep the same Python and package versions for saving and loading. These files can contain training examples. Keep them local. The project ignores `artifacts/` in Git.

## 2 · Build PricePoint

Build a small service that accepts one listing and returns a price estimate. An API is the agreement between the app asking the question and the server answering it. A browser or another Python program can follow the same agreement.

Train the project pipeline once.

```bash
python 03_train_api.py
```

This creates `artifacts/homes-v1.joblib`. The project uses [36 fictional listings](data/homes.csv), adds bedrooms and averages three neighbours. For 1,050 sq ft, two bedrooms and Clifton, their prices are 24, 21 and 29. Dividing 74 by 3 gives **24.667 million PKR** rounded to three decimals. The change from 25 comes from the new training setup. One training listing even matches these inputs exactly. This example demonstrates serving a prediction and cannot measure performance on unseen homes.

### Decide what a visitor can send

Create `my_api.py` alongside [the reference app](api.py). Begin with the input rules. JSON is a way of writing named values that both programs can read.

```python
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

class Home(BaseModel):
    # Reject unexpected keys and require the declared types.
    model_config = ConfigDict(extra="forbid", strict=True)
    sqft: int = Field(ge=800, le=1600)
    bedrooms: int = Field(ge=2, le=4)
    area: Literal["Clifton", "Gulshan", "PECHS"]
```

`ge` means greater than or equal to. `le` means less than or equal to. `Literal` lists allowed names. These limits describe our classroom sample. A perfectly real 2,500 sq ft flat is outside the app’s supported range. Requiring all three fields also gives visitors a chance to fix omissions before the pipeline fills anything automatically.

### Load once and answer many times

Append the following to your file. A server process stays alive between requests. Python runs the setup when it imports your file and calls the function whenever a valid listing arrives.

```python
from pathlib import Path

import joblib
import pandas as pd

app = FastAPI()
# Resolve the file relative to this script. Visitors cannot choose the path.
path = Path(__file__).parent / "artifacts" / "homes-v1.joblib"
pipeline = joblib.load(path)

@app.post("/predict")
def predict(home: Home):
    # FastAPI checks Home before calling this function.
    row = pd.DataFrame([home.model_dump()])  # One row with named columns
    price = pipeline.predict(row)[0]         # First and only estimate
    return {"estimate_million_pkr": round(float(price), 3),
            "model_version": "homes-v1"}
```

Run `python -m uvicorn my_api:app --host 127.0.0.1 --port 8000`. Uvicorn listens for requests. The name before the colon selects the Python file and the name after it selects the FastAPI object.

### Break a request on purpose

Open [the interactive API docs](http://127.0.0.1:8000/docs). Expand **POST /predict**, choose **Try it out**, paste this body and select **Execute**.

```json
{"sqft": 1050, "bedrooms": 2, "area": "Clifton"}
```

| Change one thing at a time | Expected result |
| --- | --- |
| Send the original | HTTP 200 with `{"estimate_million_pkr":24.667,"model_version":"homes-v1"}` |
| Change Clifton to Gulshan | HTTP 200 with 17.333 million PKR |
| Send `-50` or `"1050"` for size | HTTP 422 for the range or the type |
| Remove bedrooms or add `price_m` | HTTP 422 for a missing or unexpected field |
| Send Downtown | HTTP 422 for an unsupported area |

For a 422 response, read `detail[0].loc` to find the field and `msg` to learn what to fix. Put a print statement inside the function. Which requests reach it? A 200 tells you the request worked. You still need held-out examples to judge prediction quality.

## 3 · Compare with the finished app

Stop your server with Ctrl+C. Run these from the chapter folder.

```bash
python -m pytest -q tests
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Leave FastAPI running in terminal 1. In terminal 2, activate the same Week 3 environment and enter the same chapter folder. Start the [Streamlit interface](web/app.py).

```bash
python -m streamlit run web/app.py
```

Open [PricePoint](http://localhost:8501/) or the URL Streamlit prints. Click **Send request**. Choose **Try −50 sq ft**, send again and then **Reset**. Streamlit collects inputs and sends JSON to FastAPI at port 8000. FastAPI checks the fields and runs the model. The API root opens the interactive docs. Compare the outgoing JSON and the result. The [reference server](api.py) loads the file during startup, verifies the expected columns, declares the response fields and provides a [health check](http://127.0.0.1:8000/health). The [tests](tests/test_inference.py) verify one load across requests and that rejected inputs skip prediction.

To connect your own screen, start with a size input and a button. Add bedrooms and area after you see your first response.

```python
import httpx2 as httpx
import streamlit as st

size = st.number_input("Size in sq ft", value=1050)
if st.button("Check price"):
    # Keep the other two inputs fixed for the first experiment.
    home = {"sqft": size, "bedrooms": 2, "area": "Clifton"}
    reply = httpx.post("http://127.0.0.1:8000/predict", json=home)
    st.write(reply.status_code)
    st.json(reply.json())
```

Stop both terminals with Ctrl+C when you finish.

**Portfolio extension** · Add a comparison screen for two listings. Show which listing needs correction, the estimated difference and the model version. Include a successful request, a rejected request and a test in your repository. Document why these fictional examples cannot support real property decisions.

Next, [audit your model on twelve new homes](../12_model_inspector/README.md).
