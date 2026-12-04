# data6580_hw

## Setting
```zsh
git clone -b hw5 https://github.com/hikaru-izumitani/data6580_hw.git
```
Set a virtual environment of Python
```zsh
python -m venv .venv
```

Then, use the virtual environment of Python
```zsh
source .venv/bin/activate
```
Setup Python packages

```zsh
pip install -r requirements.txt
```
## Training ML model with mlflow
Before you let Flask app run, you need to train ML model with mlflow at least one time. After that, you need to save model_name, model_version in config.py. 

you don't have to train ML model every time when you run Flask app. It is just needed at least one time.
```zsh
mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db
```

```zsh
python3 generate_regression_model.py
```

```python
# config.py
MODELS = {
        'california-housing': {
            "1": {
                "model": None,
                "model_type": "REGRESSION",
                "mlflow_flavor": "sklearn",
                "labels": None,
                "threshold": None

            }
    }
}


```



## Run
```zsh
mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db
```
```zsh
python -m data5580_hw.app
```
