from flask import Flask, jsonify, request
from flask_cors import CORS
from forest import predict_race, train_model
import f1 as f1
from mailer import send_new_pred_email
import threading

from database import connect_to_database, check_if_table_exists, get_emails

app = Flask(__name__)
CORS(app)
cache = {"prediction": []}

def startup_app():
    with app.app_context():
        check_if_table_exists()
        train_model()
        cache['prediction'] = predict_race()

thread = threading.Thread(target=startup_app)
thread.daemon = True
thread.start()

@app.route("/predict")
def getPrediction():
    
    if len(cache['prediction']) < 1:
        cache['prediction'] = predict_race()
    
    return jsonify(cache['prediction'])

@app.route("/new_prediction")
def getNewPred():
    cache['prediction'] = predict_race()

    #Get all registered emails
    emails = get_emails()

    send_new_pred_email(emails, f"Subject: New F1 Prediction\n\nNew prediction is a available at website")
    return "New prediciton generated"

@app.route("/fastest_lap")
def getFastestLap():
    return jsonify(f1.get_fastest_lap());

@app.route("/train")
def getTrain():
    train_model()
    return jsonify({"message": "Model trained successfully"})

@app.route("/add_user", methods=["POST"])
def add_user():
    data = request.get_json()
    email = data.get("email")

    conn = connect_to_database()
    cursor = conn.cursor()
    cursor.execute("""
                   INSERT INTO emails (email) VALUES (%s)
                   """, (email,))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Email added {email}")
    send_new_pred_email([email], f"Subject: Thanks for Subscribing\n\nThank you for subscribing to the F1 Prediction Service!\n\nYou will now receive updates on the latest F1 predictions.")

    return jsonify({"message": "Email added"})





app.run("0.0.0.0", 8000)