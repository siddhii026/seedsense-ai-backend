
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from pathlib import Path

import joblib
import pandas as pd
import sqlite3
import numpy as np
import tensorflow as tf
from pwdlib import PasswordHash
from pydantic import BaseModel, EmailStr

# Password hashing configuration
password_hash = PasswordHash.recommended()

# SQLite database file stored in the backend folder
import os

DATABASE_PATH = Path(
    os.getenv(
        "DATABASE_PATH",
        str(Path(__file__).parent / "seedsense_users.db"),
    )
)



def initialize_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)


    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.commit()
    finally:
        connection.close()


# Create the users table if it doesn't exist

class SignupRequest(BaseModel):
    full_name: str
    email: EmailStr
    password: str

app = FastAPI(

    title="SeedSense AI API",
    description="API for seed quality assessment and germination-time prediction",
    version="1.0.0",
)

initialize_database()

# Load the trained wheat image-classification model
WHEAT_IMAGE_MODEL_PATH = (
    Path(__file__).parent / "wheat_image_category_model.keras"
)
WHEAT_IMAGE_LABELS_PATH = (
    Path(__file__).parent / "wheat_image_category_labels.joblib"
)

wheat_image_model = tf.keras.models.load_model(
    WHEAT_IMAGE_MODEL_PATH
)
WHEAT_IMAGE_LABELS = joblib.load(WHEAT_IMAGE_LABELS_PATH)

# Load the trained maize image-classification model
MAIZE_IMAGE_MODEL_PATH = (
    Path(__file__).parent / "maize_germination_model.keras"
)
MAIZE_IMAGE_LABELS_PATH = (
    Path(__file__).parent / "maize_germination_labels.joblib"
)

maize_image_model = tf.keras.models.load_model(
    MAIZE_IMAGE_MODEL_PATH
)
MAIZE_IMAGE_LABELS = joblib.load(MAIZE_IMAGE_LABELS_PATH)


# Load the trained wheat germination-time model
WHEAT_TIME_MODEL_PATH = (
    Path(__file__).parent / "wheat_germination_time_model.joblib"
)

wheat_time_model = joblib.load(WHEAT_TIME_MODEL_PATH)
wheat_time_model_data = joblib.load(WHEAT_TIME_MODEL_PATH)
wheat_time_model = wheat_time_model_data["model"]
WHEAT_TIME_FEATURES = wheat_time_model_data["features"]

# Load the trained maize germination-time model
MAIZE_TIME_MODEL_PATH = (
    Path(__file__).parent / "maize_germination_time_model.joblib"
)

maize_time_model_data = joblib.load(MAIZE_TIME_MODEL_PATH)
maize_time_model = maize_time_model_data["model"]
MAIZE_TIME_FEATURES = maize_time_model_data["features"]


from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def predict_wheat_image(image_bytes: bytes):
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False,
    )
    image = tf.image.resize(image, (160, 160))
    image = preprocess_input(image)
    image = tf.expand_dims(image, axis=0)

    predictions = wheat_image_model.predict(image, verbose=0)[0]
    best_index = int(np.argmax(predictions))

    return {
        "category": WHEAT_IMAGE_LABELS[best_index],
        "confidence": round(float(predictions[best_index]) * 100, 2),
    }

def predict_maize_image(image_bytes: bytes):
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False,
    )
    image = tf.image.resize(image, (160, 160))
    image = preprocess_input(image)
    image = tf.expand_dims(image, axis=0)

    prediction = maize_image_model.predict(image, verbose=0)[0]
    confidence = float(prediction[0])

    predicted_status = 1 if confidence >= 0.5 else 0

    return {
        "predicted_status": predicted_status,
        "category": MAIZE_IMAGE_LABELS.get(
            predicted_status, str(predicted_status)
        ) if isinstance(MAIZE_IMAGE_LABELS, dict) else MAIZE_IMAGE_LABELS[predicted_status],
        "confidence": round(
            (confidence if predicted_status == 1 else 1 - confidence) * 100,
            2,
        ),
    }




@app.post("/auth/signup")
def signup(payload: SignupRequest):
    full_name = payload.full_name.strip()
    email = str(payload.email).strip().lower()
    password = payload.password

    if not full_name:
        raise HTTPException(
            status_code=400,
            detail="Full name is required.",
        )

    if len(password) < 8:
        raise HTTPException(
            status_code=400,
            detail="Password must be at least 8 characters long.",
        )

    hashed_password = password_hash.hash(password)

    try:
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.execute(
                """
                INSERT INTO users (full_name, email, password_hash)
                VALUES (?, ?, ?)
                """,
                (full_name, email, hashed_password),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        )

    return {
        "message": "Account created successfully.",
        "email": email,
    }

class LoginRequest(BaseModel):
    email: EmailStr
    password: str


@app.post("/auth/login")
def login(payload: LoginRequest):
    email = str(payload.email).strip().lower()

    with sqlite3.connect(DATABASE_PATH) as connection:
        user = connection.execute(
            "SELECT id, full_name, email, password_hash "
            "FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    try:
        password_hash.verify(payload.password, user[3])
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    return {
        "message": "Login successful.",
        "user": {
            "id": user[0],
            "full_name": user[1],
            "email": user[2],
        },
    }



WHEAT_MODEL_PATH = Path(__file__).parent / "wheat_environment_model.joblib"

wheat_model_data = joblib.load(WHEAT_MODEL_PATH)
wheat_model = wheat_model_data["model"]
WHEAT_FEATURES = wheat_model_data["features"]

MAIZE_MODEL_PATH = Path(__file__).parent / "maize_environment_model.joblib"
maize_model_data = joblib.load(MAIZE_MODEL_PATH)
maize_model = maize_model_data["model"]
MAIZE_FEATURES = maize_model_data["features"]



@app.get("/")
def home():
    return {
        "message": "Welcome to SeedSense AI API!",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/assess")
async def assess_seed(
    seed_type: str = Form(...),
    temperature: float = Form(...),
    humidity: float = Form(...),
    soil_moisture: float = Form(...),
    image: UploadFile = File(...),
):
    if temperature < -10 or temperature > 70:
        raise HTTPException(
            status_code=400,
            detail="Temperature must be between -10 and 70 degrees Celsius.",
        )

    if humidity < 0 or humidity > 100:
        raise HTTPException(
            status_code=400,
            detail="Humidity must be between 0 and 100 percent.",
        )

    if soil_moisture < 0 or soil_moisture > 100:
        raise HTTPException(
            status_code=400,
            detail="Soil moisture must be between 0 and 100 percent.",
        )

    if image.content_type not in (
        "image/jpeg",
        "image/png",
        "image/webp",
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPEG, PNG, or WebP image.",
        )

    image_bytes = await image.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty.",
        )
    
    image_prediction = None

    if seed_type.strip().lower() == "wheat":
        try:
            image_prediction = predict_wheat_image(image_bytes)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="Could not process the uploaded image. Please try another image.",
            ) from exc


    result = {
        "status": "received",
        "seed_type": seed_type,
        "temperature": temperature,
        "humidity": humidity,
        "soil_moisture": soil_moisture,
        "image_filename": image.filename,
        "image_size_bytes": len(image_bytes),
        "image_prediction": image_prediction,
        "prediction": None,
        "message": (
            "Assessment received. No prediction model is connected "
            "for this seed type yet."
        ),
    }

    if seed_type.strip().lower() == "wheat":
        input_data = pd.DataFrame(
            [[temperature, humidity, soil_moisture]],
            columns=WHEAT_FEATURES,
        )

        prediction = int(wheat_model.predict(input_data)[0])
        probabilities = wheat_model.predict_proba(input_data)[0]
        
        time_input = pd.DataFrame(
            [[temperature, humidity, soil_moisture]],
            columns=WHEAT_TIME_FEATURES,
        )

        estimated_days = float(
            wheat_time_model.predict(time_input)[0]
        )

        
        result["prediction"] = {
            "predicted_status": prediction,
            "class_probabilities": {
                str(label): round(float(probability), 4)
                for label, probability in zip(
                    wheat_model.classes_,
                    probabilities,
                )
            },
            "estimated_germination_days": (
                round(estimated_days, 2) if prediction == 1 else None
            ),
            "time_estimate_note": (
                "Experimental estimate; accuracy is not yet reliable."
                if prediction == 1
                else "Germination is predicted unlikely, so no time estimate is provided."
            ),
        }


        result["message"] = (
            "Experimental Wheat model prediction completed. "
            "The meaning of the numeric classes must be verified; "
            "this is not a guarantee of actual seed germination."
        )
        
    if seed_type.strip().lower() == "maize":
        input_data = pd.DataFrame(
            [[temperature, humidity, soil_moisture]],
            columns=MAIZE_FEATURES,
        )

        prediction = int(maize_model.predict(input_data)[0])
        probabilities = maize_model.predict_proba(input_data)[0]
        image_prediction = predict_maize_image(image_bytes)
        result["image_prediction"] = image_prediction
        
        time_input = pd.DataFrame(
            [[temperature, humidity, soil_moisture]],
            columns=MAIZE_TIME_FEATURES,
        )

        estimated_days = (
            float(maize_time_model.predict(time_input)[0])
            if prediction == 1
            else None
        )


        
        result["prediction"] = {
            "predicted_status": prediction,
            "class_probabilities": {
                str(label): round(float(probability), 4)
                for label, probability in zip(
                    maize_model.classes_,
                    probabilities,
                )
            },
            "estimated_germination_days": (
                round(estimated_days, 2)
                if estimated_days is not None
                else None
            ),
            "time_estimate_note": (
                "Experimental estimate based on the maize dataset; "
                "actual germination time may vary."
                if prediction == 1
                else "Germination is predicted unlikely, so no time estimate is provided."
            ),
        }

        result["message"] = (
            "Experimental maize prediction completed. "
            "Class 0 means cannot germinate; class 1 means can germinate. "
            "Predictions and time estimates are not guarantees of actual germination."
        )



    return result


@app.post("/predict/wheat")
def predict_wheat(
    temperature: float = Form(...),
    humidity: float = Form(...),
    moisture: float = Form(...),
):
    if temperature < -10 or temperature > 70:
        raise HTTPException(
            status_code=400,
            detail="Temperature must be between -10 and 70 degrees Celsius.",
        )

    if humidity < 0 or humidity > 100:
        raise HTTPException(
            status_code=400,
            detail="Humidity must be between 0 and 100 percent.",
        )

    if moisture < 0 or moisture > 100:
        raise HTTPException(
            status_code=400,
            detail="Moisture must be between 0 and 100 percent.",
        )

    input_data = pd.DataFrame(
        [[temperature, humidity, moisture]],
        columns=WHEAT_FEATURES,
    )

    prediction = int(wheat_model.predict(input_data)[0])
    probabilities = wheat_model.predict_proba(input_data)[0]

    return {
        "seed_type": "wheat",
        "input": {
            "temperature": temperature,
            "humidity": humidity,
            "moisture": moisture,
        },
        "predicted_status": prediction,
        "class_probabilities": {
            str(label): round(float(probability), 4)
            for label, probability in zip(
                wheat_model.classes_,
                probabilities,
            )
        },
        "message": (
            "Model prediction completed. This is an experimental prediction, "
            "not a guarantee of actual seed germination."
        ),
    }

