import numpy as np
from flask import Flask, request, render_template
import pickle
flask_app = Flask(__name__,template_folder='C:\\miniproject\\templates')
model = pickle.load(open("eapsnew_rf2.pkl","rb"))
print("model loaded")
@flask_app.route("/", methods=['GET'])
def home():
    try:
        return render_template("index.html")
    except Exception as e:
        # Log the error if you have logging set up
        print(f"Error loading home page: {str(e)}")
        
@flask_app.route("/predict",methods=["POST"])
def predict():
    float_feature=[float(x) for x in request.form.values()]
    features=[np.array([30,1102,8,2,3,2,4,2,5000,1,1,2,5,1,1,5,4,1,5,0,1,0,1,0,1,0,0,0,0,0,0,0,0,0,1,0])]
    prediction=model.predict(features)
    return render_template("index.html",prediction_test="The prediction Attrition is {}".format(prediction))
if __name__=="__main_":
    flask_app.run(debug=True)