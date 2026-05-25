%%writefile Proyect.py
import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

#1. page configuration
st.set_page_config(page_title="Iris Species Classifier", layout="wide", page_icon="🌸")

#2. main title and description
st.title("🌸 Iris Species Classification Dashboard")
st.markdown("Welcome! This interactive dashboard predicts the species of an Iris flower based on its morphological features.")

#3. data loading and preprocessing
@st.cache_data
def load_data():
    df = pd.read_csv('Iris.csv')
    # Dropping 'Id' as it is irrelevant for the classification model
    df = df.drop(columns=['Id'])
    return df

df = load_data()

#4. model training workflow
@st.cache_resource
def train_model(data):
    #defining features (X) and target (y)
    X = data.drop(columns=['Species'])
    y = data['Species']
    
    #train-test split (80% training, 20% validation)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    #random forest classifier initialization and training
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    #validation predictions
    y_pred = model.predict(X_test)
    
    #metrics calculation
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='weighted'),
        'Recall': recall_score(y_test, y_pred, average='weighted'),
        'F1 Score': f1_score(y_test, y_pred, average='weighted')
    }
    
    return model, metrics

rf_model, model_metrics = train_model(df)

#5. sidebar: user input panel
st.sidebar.header("Input Flower Features")
st.sidebar.write("Adjust the sliders to enter the features of the flower you want to classify:")

sepal_length = st.sidebar.slider("Sepal Length (cm)", float(df['SepalLengthCm'].min()), float(df['SepalLengthCm'].max()), float(df['SepalLengthCm'].mean()))
sepal_width = st.sidebar.slider("Sepal Width (cm)", float(df['SepalWidthCm'].min()), float(df['SepalWidthCm'].max()), float(df['SepalWidthCm'].mean()))
petal_length = st.sidebar.slider("Petal Length (cm)", float(df['PetalLengthCm'].min()), float(df['PetalLengthCm'].max()), float(df['PetalLengthCm'].mean()))
petal_width = st.sidebar.slider("Petal Width (cm)", float(df['PetalWidthCm'].min()), float(df['PetalWidthCm'].max()), float(df['PetalWidthCm'].mean()))

#creating a dataframe for the user input
user_input = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]], 
                          columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])

#prediction
prediction = rf_model.predict(user_input)[0]

#6. main dashboard layout
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Model Performance Metrics")
    st.write("Validation metrics using a **Random Forest Classifier**:")
    
    #displaying metrics
    st.metric("Accuracy", f"{model_metrics['Accuracy']:.2f}")
    st.metric("Precision (Weighted)", f"{model_metrics['Precision']:.2f}")
    st.metric("Recall (Weighted)", f"{model_metrics['Recall']:.2f}")
    st.metric("F1 Score (Weighted)", f"{model_metrics['F1 Score']:.2f}")
    
    st.divider()
    st.subheader("Prediction Result")
    st.success(f"**Predicted Species:** {prediction}")

with col2:
    st.subheader("📈 3D Scatter Plot: Dataset vs User Input")
    st.write("Visualize how your input compares to the rest of the dataset.")
    
    #prepare data for 3D Plot
    df_plot = df.copy()
    df_plot['Data Point'] = 'Original Dataset'
    
    user_plot_data = user_input.copy()
    user_plot_data['Species'] = prediction
    user_plot_data['Data Point'] = '⭐ YOUR INPUT ⭐'
    
    df_combined = pd.concat([df_plot, user_plot_data], ignore_index=True)
    
    #3D scatter plot
    fig_3d = px.scatter_3d(df_combined, x='PetalLengthCm', y='SepalLengthCm', z='PetalWidthCm',
                           color='Species', symbol='Data Point',
                           color_discrete_map={
                               'Iris-setosa': '#1f77b4',
                               'Iris-versicolor': '#ff7f0e',
                               'Iris-virginica': '#2ca02c'
                           },
                           size_max=10, opacity=0.8)
    
    fig_3d.update_traces(marker=dict(size=6, line=dict(width=1, color='DarkSlateGrey')))
    st.plotly_chart(fig_3d, use_container_width=True)

#7. additional visualizations
st.divider()
st.subheader("Additional Exploratory Analysis")
st.write("Below is a scatter matrix (pairplot) showing the distributions and relationships between the morphological features of the dataset.")

#using seaborn for the pairplot
fig_pair = sns.pairplot(df, hue='Species', palette='Set2')
st.pyplot(fig_pair.fig)

st.caption("Developed by Sebastian Martinez - Universidad de la Costa (CUC)")