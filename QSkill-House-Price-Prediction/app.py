
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="EstateIQ | Property Intelligence",
    page_icon="🏠",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172235;
    padding: 22px;
    border: 1px solid #334155;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

[data-testid="stMetricLabel"] {
    color: #e2e8f0;
}

h1, h2, h3 {
    color: #e2e8f0 !important;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    width: 100%;
}

.hero {
    background: linear-gradient(
        120deg, #172554, #0f172a
    );
    padding: 30px;
    border: 1px solid #334155;
    border-radius: 16px;
    margin-bottom: 24px;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():

    return {
        "Linear Regression": joblib.load(
            BASE / "models" / "linear_regression.joblib"
        ),

        "Random Forest": joblib.load(
            BASE / "models" / "random_forest.joblib"
        )
    }


@st.cache_data
def load_data():

    with open(
        BASE / "models" / "metadata.json",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    df = pd.read_csv(
        BASE / "data" / "cleaned_data.csv"
    )

    return metadata, df


try:

    models = load_models()
    metadata, df = load_data()

except FileNotFoundError:

    st.error(
        "Model files not found. "
        "Run python train_model.py first."
    )

    st.stop()


if "history" not in st.session_state:

    st.session_state.history = []


# Sidebar

st.sidebar.title("🏠 EstateIQ")

st.sidebar.caption(
    "AI-Powered Property Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Price Prediction",
        "Market Analytics",
        "Model Performance",
        "Prediction History",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("Developed by")

st.sidebar.markdown(
    "**Kankala Pranay Chandra**"
)

st.sidebar.caption(
    "QSkill Python Development Internship"
)

st.caption(
    "Educational estimates based on historical "
    "Bengaluru housing data. Not live market valuations."
)


# OVERVIEW

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <h1>EstateIQ</h1>
        <h3>Intelligent House Price Prediction</h3>
        <p>
        Machine Learning powered real estate analytics
        and property price estimation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Original Dataset",
        f"{metadata['original_records']:,}"
    )

    c2.metric(
        "Cleaned Records",
        f"{metadata['cleaned_records']:,}"
    )

    c3.metric(
        "Locations",
        len(metadata["locations"])
    )

    c4.metric("ML Models", len(models))

    st.divider()

    st.subheader("Property Market Overview")

    left, right = st.columns(2)

    with left:

        st.metric(
            "Median Property Price",
            f"₹{df['price'].median():,.2f} L"
        )

        st.metric(
            "Average Property Area",
            f"{df['total_sqft'].mean():,.0f} sqft"
        )

    with right:

        st.image(
            str(
                BASE / "outputs" / "location_analysis.png"
            )
        )

    st.subheader("Platform Capabilities")

    st.write(
        "• Machine Learning based price prediction"
    )

    st.write(
        "• Historical property market analysis"
    )

    st.write(
        "• Linear Regression and Random Forest comparison"
    )

    st.write(
        "• Prediction history and CSV export"
    )


# PRICE PREDICTION

elif page == "Price Prediction":

    st.title("Property Price Prediction")

    st.write(
        "Enter property specifications to estimate its value."
    )

    with st.form("prediction_form"):

        left, right = st.columns(2)

        with left:

            location = st.selectbox(
                "Property Location",
                metadata["locations"]
            )

            sqft = st.number_input(
                "Total Area (Square Feet)",
                min_value=300,
                max_value=20000,
                value=1500,
                step=50
            )

        with right:

            bhk = st.selectbox(
                "Number of Bedrooms",
                list(range(1, 11)),
                index=2
            )

            bath = st.selectbox(
                "Number of Bathrooms",
                list(range(1, 11)),
                index=1
            )

        algorithm = st.selectbox(
            "Prediction Algorithm",
            list(models.keys())
        )

        submitted = st.form_submit_button(
            "Predict Property Price"
        )

    if submitted:

        if sqft / bhk < 250 or bath > bhk + 2:

            st.warning(
                "These specifications are outside "
                "the model's training constraints."
            )

        else:

            input_data = pd.DataFrame([{
                "location": location,
                "total_sqft": sqft,
                "bhk": bhk,
                "bath": bath
            }])

            prediction = float(
                models[algorithm].predict(input_data)[0]
            )

            if prediction <= 0:

                st.warning(
                    "The model could not produce a "
                    "realistic estimate for these inputs."
                )

            else:

                price_rupees = prediction * 100000

                st.success(
                    "Property price estimation completed."
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Estimated Price",
                    f"₹{prediction:,.2f} L"
                )

                c2.metric(
                    "Total Value",
                    f"₹{price_rupees:,.0f}"
                )

                c3.metric(
                    "Price per Sqft",
                    f"₹{price_rupees / sqft:,.0f}"
                )

                st.session_state.history.append({
                    "Location": location,
                    "Area": sqft,
                    "Bedrooms": bhk,
                    "Bathrooms": bath,
                    "Model": algorithm,
                    "Price (Lakhs)": round(prediction, 2)
                })

                st.info(
                    "This is a statistical estimate, "
                    "not a certified property valuation."
                )


# MARKET ANALYTICS

elif page == "Market Analytics":

    st.title("Real Estate Market Analytics")

    location = st.selectbox(
        "Select Location",
        ["All Locations"] + sorted(
            df["location"].unique().tolist()
        )
    )

    filtered = df.copy()

    if location != "All Locations":

        filtered = filtered[
            filtered["location"] == location
        ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Properties", len(filtered))

    c2.metric(
        "Median Price",
        f"₹{filtered['price'].median():,.2f} L"
    )

    c3.metric(
        "Average Area",
        f"{filtered['total_sqft'].mean():,.0f} sqft"
    )

    st.subheader("Median Price by Bedrooms")

    st.bar_chart(
        filtered.groupby("bhk")["price"].median()
    )

    st.subheader("Area vs Property Price")

    st.scatter_chart(
        filtered,
        x="total_sqft",
        y="price"
    )

    st.subheader("Dataset Explorer")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Property Dataset",
        filtered.to_csv(index=False),
        file_name="property_data.csv",
        mime="text/csv"
    )


# MODEL PERFORMANCE

elif page == "Model Performance":

    st.title("Machine Learning Performance")

    metrics = pd.DataFrame(metadata["metrics"])

    st.write(
        "Evaluation using a held-out 20% test dataset."
    )

    for result in metadata["metrics"]:

        st.subheader(result["Model"])

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "R² Score",
            f"{result['R2']:.4f}"
        )

        c2.metric(
            "MAE",
            f"₹{result['MAE']:.2f} L"
        )

        c3.metric(
            "RMSE",
            f"₹{result['RMSE']:.2f} L"
        )

    st.divider()

    st.subheader("Model Comparison")

    st.dataframe(
        metrics.round(4),
        use_container_width=True,
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        st.image(
            str(
                BASE / "outputs" /
                "actual_vs_predicted.png"
            )
        )

    with right:

        st.image(
            str(
                BASE / "outputs" /
                "model_comparison.png"
            )
        )

    st.subheader("Feature Correlation")

    st.image(
        str(
            BASE / "outputs" /
            "correlation_heatmap.png"
        )
    )

    st.caption(
        "R² measures explained variance. "
        "MAE and RMSE measure prediction errors in lakhs."
    )


# PREDICTION HISTORY

elif page == "Prediction History":

    st.title("Prediction History")

    if not st.session_state.history:

        st.info(
            "No predictions yet. "
            "Visit Price Prediction to get started."
        )

    else:

        history = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Export Prediction History",
            history.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    st.caption(
        "History is stored for the current session."
    )


# ABOUT

elif page == "About Project":

    st.title("About EstateIQ")

    st.markdown("""
    ### Project Objective

    Predict residential property prices using
    Machine Learning and historical Bengaluru housing data.

    ### Machine Learning Algorithms

    - Linear Regression
    - Random Forest Regression

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit
    - Joblib

    ### Developer

    **Kankala Pranay Chandra**

    B.Tech Computer Science and Engineering

    ### Internship

    QSkill Python Development Internship - Task 2

    ### Dataset

    [Bengaluru House Price Data - Kaggle](
    https://www.kaggle.com/amitabhajoy/bengaluru-house-price-data)

    ### GitHub

    [Developer Profile](https://github.com/pranaychandra06)

    ### Disclaimer

    This application is developed for educational
    purposes and does not provide live real estate
    valuations.
    """)

st.divider()

st.caption(
    "EstateIQ | Property Intelligence System | "
    "Developed by Kankala Pranay Chandra"
)
