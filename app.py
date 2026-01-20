import gradio as gr
import pandas as pd
import joblib
import numpy as np

# Load the trained model
model = joblib.load("best_attrition_model.pkl")

# Prediction function
def predict_attrition(age, business_travel, daily_rate, department, distance_from_home,
                     education, education_field, employee_number, environment_satisfaction, gender,
                     hourly_rate, job_involvement, job_level, job_role, job_satisfaction,
                     marital_status, monthly_income, monthly_rate, num_companies_worked,
                     over_time, percent_salary_hike, performance_rating, 
                     relationship_satisfaction, stock_option_level, total_working_years,
                     training_times_last_year, work_life_balance, years_at_company,
                     years_in_current_role, years_since_last_promotion, years_with_curr_manager):
    
    # Create input DataFrame
    input_data = pd.DataFrame([[
        age, business_travel, daily_rate, department, distance_from_home,
        education, education_field, employee_number, environment_satisfaction, gender,
        hourly_rate, job_involvement, job_level, job_role, job_satisfaction,
        marital_status, monthly_income, monthly_rate, num_companies_worked,
        over_time, percent_salary_hike, performance_rating,
        relationship_satisfaction, stock_option_level, total_working_years,
        training_times_last_year, work_life_balance, years_at_company,
        years_in_current_role, years_since_last_promotion, years_with_curr_manager
    ]], columns=[
        'Age', 'BusinessTravel', 'DailyRate', 'Department', 'DistanceFromHome',
        'Education', 'EducationField', 'EmployeeNumber', 'EnvironmentSatisfaction', 'Gender',
        'HourlyRate', 'JobInvolvement', 'JobLevel', 'JobRole', 'JobSatisfaction',
        'MaritalStatus', 'MonthlyIncome', 'MonthlyRate', 'NumCompaniesWorked',
        'OverTime', 'PercentSalaryHike', 'PerformanceRating',
        'RelationshipSatisfaction', 'StockOptionLevel', 'TotalWorkingYears',
        'TrainingTimesLastYear', 'WorkLifeBalance', 'YearsAtCompany',
        'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager'
    ])
    
    # Feature engineering
    input_data['ExperienceBeforeJoining'] = input_data['TotalWorkingYears'] - input_data['YearsAtCompany']
    input_data['IncomePerYear'] = input_data['MonthlyIncome'] / (input_data['YearsAtCompany'] + 1)
    input_data['AgeGroup'] = pd.cut(input_data['Age'], bins=[0, 30, 40, 50, 100], 
                                     labels=['Young', 'Mid', 'Senior', 'Veteran'])
    
    # Predict
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    # Format output
    result = "Will Leave" if prediction == 1 else "Will Stay"
    confidence = probability[prediction] * 100
    
    return f"{result}\nConfidence: {confidence:.2f}%"

# Create Gradio interface
demo = gr.Interface(
    fn=predict_attrition,
    inputs=[
        gr.Slider(18, 60, value=30, step=1, label="Age"),
        gr.Dropdown(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], label="Business Travel"),
        gr.Number(value=800, label="Daily Rate"),
        gr.Dropdown(["Sales", "Research & Development", "Human Resources"], label="Department"),
        gr.Slider(1, 29, value=5, step=1, label="Distance From Home (km)"),
        gr.Slider(1, 5, value=3, step=1, label="Education (1=Below College, 5=Doctor)"),
        gr.Dropdown(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"], 
                   label="Education Field"),
        gr.Number(value=1, label="Employee Number"),
        gr.Slider(1, 4, value=3, step=1, label="Environment Satisfaction"),
        gr.Radio(["Male", "Female"], label="Gender"),
        gr.Number(value=65, label="Hourly Rate"),
        gr.Slider(1, 4, value=3, step=1, label="Job Involvement"),
        gr.Slider(1, 5, value=2, step=1, label="Job Level"),
        gr.Dropdown(["Sales Executive", "Research Scientist", "Laboratory Technician", 
                    "Manufacturing Director", "Healthcare Representative", "Manager",
                    "Sales Representative", "Research Director", "Human Resources"], 
                   label="Job Role"),
        gr.Slider(1, 4, value=3, step=1, label="Job Satisfaction"),
        gr.Dropdown(["Single", "Married", "Divorced"], label="Marital Status"),
        gr.Number(value=5000, label="Monthly Income"),
        gr.Number(value=14000, label="Monthly Rate"),
        gr.Slider(0, 9, value=2, step=1, label="Number of Companies Worked"),
        gr.Radio(["Yes", "No"], label="Over Time"),
        gr.Slider(11, 25, value=15, step=1, label="Percent Salary Hike"),
        gr.Slider(3, 4, value=3, step=1, label="Performance Rating"),
        gr.Slider(1, 4, value=3, step=1, label="Relationship Satisfaction"),
        gr.Slider(0, 3, value=1, step=1, label="Stock Option Level"),
        gr.Slider(0, 40, value=10, step=1, label="Total Working Years"),
        gr.Slider(0, 6, value=3, step=1, label="Training Times Last Year"),
        gr.Slider(1, 4, value=3, step=1, label="Work Life Balance"),
        gr.Slider(0, 40, value=5, step=1, label="Years At Company"),
        gr.Slider(0, 18, value=3, step=1, label="Years In Current Role"),
        gr.Slider(0, 15, value=1, step=1, label="Years Since Last Promotion"),
        gr.Slider(0, 17, value=3, step=1, label="Years With Current Manager")
    ],
    outputs=gr.Textbox(label="Prediction Result"),
    title="Employee Attrition Predictor",
    description="Predict whether an employee will leave the company based on HR data. Built with Random Forest."
)

if __name__ == "__main__":
    demo.launch()


