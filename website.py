
# NESTWORTH AI - House Price Prediction

import pandas as pd
from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# 1. Training data
house_data = {
    "rooms": [2, 3, 4, 2, 5, 3, 4, 6, 3, 5],
    "washrooms": [1, 2, 3, 1, 4, 2, 3, 4, 2, 3],
    "floor_area": [80, 120, 180, 70, 250, 140, 200, 300, 130, 230],
    "storeys": [1, 1, 2, 1, 2, 2, 2, 3, 1, 2],
    "car_spaces": [0, 1, 2, 0, 2, 1, 2, 3, 1, 2],
    "asking_price": [
        1500000, 2500000, 4000000, 1300000,
        6000000, 3000000, 4500000, 7500000,
        2700000, 5200000
    ]
}

# 2. Convert data into a DataFrame
house_table = pd.DataFrame(house_data)

# 3. Separate input and output
features = house_table[
    ["rooms", "washrooms", "floor_area",
     "storeys", "car_spaces"]
]

target = house_table["asking_price"]

# 4. Train the Machine Learning model
price_estimator = LinearRegression()
price_estimator.fit(features, target)

print("NESTWORTH AI model is ready!")


# 5. Website homepage
@app.route("/", methods=["GET", "POST"])
def homepage():

    estimated_value = None
    error_message = None

    if request.method == "POST":

        try:
            property_input = {
                "rooms": int(request.form["rooms"]),
                "washrooms": int(request.form["washrooms"]),
                "floor_area": float(request.form["floor_area"]),
                "storeys": int(request.form["storeys"]),
                "car_spaces": int(request.form["car_spaces"])
            }

            if (
                property_input["rooms"] < 0
                or property_input["washrooms"] < 0
                or property_input["floor_area"] <= 0
                or property_input["storeys"] < 1
                or property_input["car_spaces"] < 0
            ):
                raise ValueError

            property_table = pd.DataFrame([property_input])

            estimated_value = price_estimator.predict(
                property_table
            )[0]

        except (ValueError, TypeError):
            error_message = "Please enter valid house information."

    return render_template(
        "predictor.html",
        estimated_value=estimated_value,
        error_message=error_message
    )


# 6. Run the application
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
