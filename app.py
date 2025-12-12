# app.py
from fastapi import FastAPI
import pickle
import os

app = FastAPI()

MODEL_PATH = "model.pkl"

# 起動時にモデルを読み込み
model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)


@app.get("/")
def root():
    return {"message": "盆栽の箱選びAI APIが起動しました！"}


@app.post("/predict")
def predict(features: dict):
    """
    商品の特徴量（features）を受け取り、
    学習済みモデルで箱サイズを予測して返す。
    """
    if model is None:
        return {"error": "model.pkl が見つからないため推論できません"}

    try:
        # AzureML のモデルが dict → list 形式かどうかで変わる
        X = [list(features.values())]
        pred = model.predict(X)
        return {"box_size": str(pred[0])}

    except Exception as e:
        return {"error": f"推論中にエラー: {str(e)}"}


@app.post("/feedback")
def feedback(data: dict):
    """
    選択エラーがあった場合などのフィードバック用。
    ここでは受け取るだけ（保存は後で実装）。
    """
    return {"status": "feedback_received", "data": data}

