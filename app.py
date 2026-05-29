from pathlib import Path
import pickle

import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("random_forest_model.pkl")

st.set_page_config(
    page_title="Titanic Survival Prediction",
    layout="centered",
)

SEX_MAP = {"Female": 0, "Male": 1}
EMBARKED_MAP = {
    "Cherbourg (C)": 0,
    "Queenstown (Q)": 1,
    "Southampton (S)": 2,
}


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


def main():
    model = load_model()

    st.title("Titanic Survival Prediction")
    st.caption("Predict whether a passenger survived or not")

    with st.form("prediction_form"):
        pclass_label = st.selectbox(
            "Passenger Class",
            ["1st Class", "2nd Class", "3rd Class"],
        )
        sex_label = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=0.0, max_value=120.0, value=30.0, step=1.0)
        sibsp = st.number_input("Siblings / Spouse", min_value=0, value=0, step=1)
        parch = st.number_input("Parents / Children", min_value=0, value=0, step=1)
        fare = st.number_input("Fare", min_value=0.0, value=32.2, step=1.0)
        embarked_label = st.selectbox(
            "Embarked",
            ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"],
        )

        submitted = st.form_submit_button("Predict Survival")

    if submitted:
        pclass = int(pclass_label[0])

        features = pd.DataFrame(
            [
                {
                    "Pclass": pclass,
                    "Sex": SEX_MAP[sex_label],
                    "Age": age,
                    "SibSp": sibsp,
                    "Parch": parch,
                    "Fare": fare,
                    "Embarked": EMBARKED_MAP[embarked_label],
                }
            ]
        )

        prediction = model.predict(features)[0]

        if prediction == 1:
            st.success("Passenger Survived")
        else:
            st.error("Passenger Didn't Survive")


if __name__ == "__main__":
    main()
