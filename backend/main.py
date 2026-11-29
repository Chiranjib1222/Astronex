
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes.solar import router as solar_router
from routes.cme import router as cme_router
from routes.geomagnetic import router as noaa_router
from routes.overview import router as overview_router
from routes.prediction import router as prediction_router


app = FastAPI(
    title="ASTRONEX API",
    description="AI-Powered Space Weather Intelligence",
    version="1.0.0"
)


# CORS CONFIGURATION
app.add_middleware(
    CORSMiddleware,

    # Main frontend and local development URLs
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://astronex-six.vercel.app",
        "https://astronex-jv323tlc8-hexa-elites1.vercel.app",
    ],

    # Allow Vercel preview deployment domains
    allow_origin_regex=r"https://.*\.vercel\.app",

    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# REGISTER API ROUTERS
app.include_router(solar_router)
app.include_router(cme_router)
app.include_router(noaa_router)
app.include_router(overview_router)

app.include_router(
    prediction_router,
    prefix="/api/prediction",
    tags=["AI Prediction"]
)


# ROOT ENDPOINT
@app.get("/")
def home():
    return {
        "message": "Welcome to ASTRONEX API",
        "status": "Running",
        "project": "ASTRONEX Space Weather Intelligence"
    }
