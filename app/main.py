from fastapi import FastAPI


app = FastAPI(
    title="US Delivery AI Support",
    description="AI-powered support ticket triage system",
    version="0.1.0",
)


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "US Delivery AI Support is running",
    }