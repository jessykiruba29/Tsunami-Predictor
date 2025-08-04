from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from predictor import predict_tsunami, get_predicted_dates

app = FastAPI()

class TsunamiInput(BaseModel):
    date_str: str
    district: str

@app.post("/predict-tsunami")
async def predict_route(input: TsunamiInput):
    is_tsunami = predict_tsunami(input.date_str, input.district)
    return {"tsunami_predicted": is_tsunami}

@app.get("/tsunami-dates")
async def get_all_tsunami_dates(district: str = Query(..., description="District name")):
    return {"predicted_tsunami_dates": get_predicted_dates(district)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
