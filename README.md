# 🏠 Real Estate Investment Advisor

This is an end-to-end Machine Learning project that predicts real estate property prices and helps users decide whether a property is a good investment or not.

The project also includes a Streamlit web application where users can enter property details and get instant predictions.

--------------------------------------------------

## 📌 Project Overview

In this project, I built a complete machine learning pipeline starting from raw data to deployment.

The main goal of this project is:
- To predict property prices accurately
- To help users make smart investment decisions
- To provide a simple and interactive UI using Streamlit

--------------------------------------------------

## 🚀 What I Did in This Project

- Cleaned and preprocessed the dataset
- Performed Exploratory Data Analysis (EDA)
- Created new features using Feature Engineering
- Built and trained Machine Learning models
- Used:
  - Regression Model → for price prediction
  - Classification Model → for investment decision
- Evaluated and selected best models
- Saved models using Pickle
- Built and deployed a Streamlit web application

--------------------------------------------------

## 📊 Machine Learning Workflow

1. Data Cleaning
   - Removed unnecessary columns (ID, Locality)
   - Handled missing values

2. Feature Engineering
   - Created new features:
     - Age of Property
     - Age Bucket
     - Amenity Count

3. Target Creation
   - Future Price (5 years growth)
   - Good Investment (Yes/No classification)

4. Encoding
   - Converted categorical data using Label Encoding

5. EDA (Exploratory Data Analysis)
   - Price Distribution
   - Size vs Price
   - Property Type Comparison
   - Top Cities Analysis
   - Correlation Heatmap

6. Model Building
   - Regression model for price prediction
   - Classification model for investment prediction

7. Model Saving
   - Saved models and encoders using Pickle

--------------------------------------------------

## 🌐 Streamlit Application

An interactive web application built using Streamlit.

### 🔹 User Inputs:
- BHK
- Size (SqFt)
- Bathrooms
- Floor Number & Total Floors
- Year Built
- City & Property Type
- Furnished Status
- Nearby Schools & Hospitals
- Public Transport Accessibility
- Amenities (Gym, Pool, Garden, etc.)

### 🔹 Outputs:
- 💰 Estimated Property Price (Lakhs & INR)
- 📊 Price per SqFt
- 📈 Investment Decision (Yes / No)
- 🔮 Future Price (5 Years)

--------------------------------------------------

## 📌 Future Improvements

- Add real-time property data
- Improve model accuracy with more data
- Deploy on cloud platforms
- Add map-based visualization

--------------------------------------------------

## 👨‍💻 Author

Anurag Ram



