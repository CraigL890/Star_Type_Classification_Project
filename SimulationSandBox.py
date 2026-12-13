import numpy as np 
import pandas as pd 
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier ,plot_tree
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score , classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv('Stars.csv')


def Changestarname(df):
    df.replace({
        'Type': {
            0: 'Red Dwarf',
            1: 'Brown Dwarf',
            2: 'White Dwarf',
            3: 'Main Sequence',
            4: 'Super Giants',
            5: 'Hyper Giants'
        }
    }, inplace=True)
    return df


def HowManyStars(df):
   count = (df['Type'] == 'Red Dwarf').sum()
   star_count = df['Type'].value_counts()
   print("The number of Red Dwarfs are : ", count )
   print("Count of all star types:")
   print(star_count)
   return df


def LookingIntoRedGiants(df):
    condition = (df['Type'] == 'Super Giants') & (df['Temperature'] <= 3300 )
    hot_giants = df[condition]
    print(hot_giants.head())
    return df


def tempVsSize(df):
    plt.figure(figsize=(11, 7))
    sns.scatterplot(
        data=df,
        x="Temperature",  
        y="R",  
        hue="Type",  
        palette="deep",
        alpha=0.8,
        s=70,
    )
    plt.yscale("log")
    plt.gca().invert_xaxis()
    plt.title(
        "Stellar Temprature Compared to Size (Relative to the Sun)",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Temperature (K) [Hotter ➔ Cooler]", fontsize=12)
    plt.ylabel("Radius Relative to Sun ($R/R_o$, Log Scale)", fontsize=12)
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(title="Star Type", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.show()
    return df



def AreaPlot(df):

    plt.figure(figsize=(10, 6))
    plot_df = df.copy()
    sun_row = pd.DataFrame(
      {"Type": ["The Sun"], "R": [1.0], "Temperature": [5778]}
    )
    plot_df = pd.concat([plot_df, sun_row],ignore_index=True)

    
    avg_radius = plot_df.groupby("Type")["R"].mean().reset_index()

    sns.barplot(data=avg_radius, x="Type", y="R", hue="Type", palette="deep", legend=False)
    plt.yscale("log")
    plt.title(
        "Average Radius by Star Type", fontsize=14, fontweight="bold"
    )
    plt.xlabel("Star Type", fontsize=12)
    plt.ylabel("Mean Radius Relative to Sun ($R/R_o$, Log Scale)", fontsize=12)
    plt.xticks(rotation=15)
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()
    return df

def train_star_model(df):
    x = df[["Temperature","R"]]
    y = df["Type"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,y,test_size= 0.33, random_state=42
    )
    print("Training samples:", x_train.shape[0])
    print("Testing samples:", x_test.shape[0])
    model = RandomForestClassifier(random_state=42)
    model.fit(x_train,y_train)
    y_prediction = model.predict(x_test)
    accuracy = accuracy_score(y_test,y_prediction)
    print(f"Model Accuracy: {accuracy * 100:.2f}%\n")

    print("Detailed Classification Report:")
    print(classification_report(y_test, y_prediction))
    return model , x_test , y_test


def predict_star(model, temp, radius):
    
    Prediction =pd.DataFrame(
        { "Temperature": [temp], "R": [radius],}
    )
    y_prediction = model.predict(Prediction)
    print("Models prediction suggests the star is a: " , y_prediction[0])

    return y_prediction[0]


def Confusion_Matrix(model ,x_test ,y_test):

    predictions = model.predict(x_test)
    cm = confusion_matrix(y_test, predictions, labels=model.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=model.classes_)
    disp.plot()

    plt.show()
  






df = Changestarname(df)
df = HowManyStars(df)
df = LookingIntoRedGiants(df)
df = tempVsSize(df)
df = AreaPlot(df)
model , x_test , y_test = train_star_model(df)
predict_star(model, 5778, 1.0)
Confusion_Matrix(model, x_test, y_test)
print(df.head())