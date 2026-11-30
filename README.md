# Fruit Juice Prediction System

This application uses a copied copy of the trained Swin-Tiny model. The original checkpoint and training workspace are not moved or modified.

## Files

- `app.py`: Streamlit image prediction application
- `models/Swin_Tiny_best.pth`: Copied trained model checkpoint
- `assets/validation_model_comparison.csv`: Validation ranking information
- `requirements.txt`: Python dependencies

## Run the web app

```bash
cd /Users/rajeethan/Desktop/System
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Run the mobile API

```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

The API provides `GET /` and `POST /predict`.

## Run the Expo app

```bash
cd mobile
npm install
npx expo install expo-image-picker
EXPO_PUBLIC_API_URL=http://YOUR_COMPUTER_IP:8000 npm start
```

Open the project in Expo Go. Replace `YOUR_COMPUTER_IP` with this computer's local network IP address.

Open the local address printed by Streamlit, then upload a JPG, PNG, HEIC, or HEIF image.
