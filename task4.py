import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob

# Load dataset
df = pd.read_csv("twitter_training.csv", header=None)

# Give column names
df.columns = ["ID", "Topic", "Sentiment", "Text"]

# Remove empty rows
df = df.dropna()

# Function to classify sentiment
def get_sentiment(text):
    analysis = TextBlob(str(text))
    
    if analysis.sentiment.polarity > 0:
        return "Positive"
    elif analysis.sentiment.polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Create new sentiment column
df["Predicted_Sentiment"] = df["Text"].apply(get_sentiment)

# Show first rows
print("First 5 Rows")
print(df.head())

# Count sentiments
sentiment_counts = df["Predicted_Sentiment"].value_counts()

print("\nSentiment Counts")
print(sentiment_counts)

# Bar Chart
plt.figure(figsize=(6,4))
sentiment_counts.plot(kind="bar")

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")

plt.show()

# Pie Chart
plt.figure(figsize=(6,6))
sentiment_counts.plot(kind="pie", autopct="%1.1f%%")

plt.title("Sentiment Percentage")
plt.ylabel("")

plt.show()