from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from flask import render_template, request

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Mock user data for login
users = {'user1': 'password123'}

@app.route('/')
def home():
    return render_template('index.html')

# Register page
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        # You can store this in a database
        users[username] = password
        flash('Registration successful!', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

# Login page
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        if username in users and users[username] == password:
            return redirect(url_for('prediction'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')


@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    # Load dataset
    data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

    # Exclude irrelevant columns
    feature_names = data.drop(columns=["customerID", "Churn"]).columns.tolist()

    # Encode 'Churn' target
    data['Churn'] = data['Churn'].apply(lambda x: 1 if x == "Yes" else 0)
    label = data["Churn"]

    # Identify categorical columns
    categorical_columns = data.select_dtypes(include='object').columns.tolist()

    # Prepare input_fields list for rendering
    input_fields = []
    for col in feature_names:
        if col in categorical_columns:
            unique_values = sorted(data[col].dropna().unique().tolist())
            input_fields.append({'name': col, 'type': 'select', 'options': unique_values})
        else:
            input_fields.append({'name': col, 'type': 'text'})

    if request.method == 'POST':
        input_data = []
        selected_features = []
        encoders = {}  # Store encoders for categorical fields

        # Encode categorical features
        for field in input_fields:
            col = field['name']
            val = request.form.get(col)

            if val is None or val.strip() == "":
                return render_template('prediction.html', error=f"Please enter a value for '{col}'", input_fields=input_fields)

            selected_features.append(col)

            if field['type'] == 'select':
                le = LabelEncoder()
                data[col] = le.fit_transform(data[col])
                try:
                    val_encoded = le.transform([val])[0]
                except:
                    return render_template('prediction.html', error=f"Invalid value '{val}' for '{col}'", input_fields=input_fields)
                input_data.append(val_encoded)
                encoders[col] = le
            else:
                try:
                    input_data.append(float(val))
                except ValueError:
                    return render_template('prediction.html', error=f"'{val}' must be a numeric value for '{col}'", input_fields=input_fields)

        # Training data
        X = data[selected_features]
        y = label

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # Train the model
        model = RandomForestClassifier()
        model.fit(X_train, y_train)

        # Make prediction
        prediction = model.predict([input_data])[0]
        probas = model.predict_proba([input_data])[0]
        probability = probas[1] if len(probas) > 1 else probas[0]

        result_text = "Yes (Churn)" if prediction == 1 else "No (Not Churn)"
        probability_percent = f"{probability * 100:.2f}%"

        return render_template('prediction.html',
                               result=result_text,
                               probability=probability_percent,
                               input_fields=input_fields)

    # GET request
    return render_template('prediction.html', input_fields=input_fields)


@app.route('/graph')
def graph():
    # Create a graph for demo purposes
    data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    sns.set(style="white", palette="deep", color_codes=True)
    sns.despine(left=True)
    plt.figure(figsize=(10, 6))
    sns.countplot(x="Churn", data=data)
    plt.title('Churn Distribution')

    # Save the plot to a BytesIO object and convert it to base64
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_data = base64.b64encode(img.getvalue()).decode('utf8')
    return render_template('graph.html', plot_data=plot_data)


if __name__ == '__main__':
    app.run(debug=True)
