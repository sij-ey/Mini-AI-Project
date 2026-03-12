import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# --- STEP 1: LOAD OR CREATE DATA ---
try:
    df = pd.read_csv('nairobi_houses.csv')
    print("Success: Loaded nairobi_houses.csv")
except FileNotFoundError:
    print("File not found. Generating dummy Kenyan housing data for visualization...")
    # Creating a realistic dataset for Nairobi
    data = {
        'Location': np.random.choice(['Karen', 'Kilimani', 'Westlands', 'Ruaka', 'Syokimau', 'Langata'], 500),
        'Size_sqm': np.random.randint(50, 500, 500),
        'Bedrooms': np.random.randint(1, 6, 500),
        'Bathrooms': np.random.randint(1, 5, 500),
        'Gated_Community': np.random.choice([0, 1], 500)
    }
    # Price logic: Base price + (Size * 80k) + (Bedroom * 1M) + (Gated * 2M) + noise
    df = pd.DataFrame(data)
    df['Price'] = 2000000 + (df['Size_sqm'] * 85000) + (df['Bedrooms'] * 1500000) + (df['Gated_Community'] * 3000000)
    df['Price'] += np.random.normal(0, 1000000, 500) # Add some market noise

# --- STEP 2: STYLING ---
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# --- VISUALIZATION 1: PRICE DISTRIBUTION (MATPLOTLIB/SEABORN) ---
plt.figure()
sns.histplot(df['Price'], kde=True, color='teal')
plt.title('Figure 4.1: Distribution of House Prices in Nairobi')
plt.xlabel('Price (KSh)')
plt.ylabel('Frequency')
plt.ticklabel_format(style='plain', axis='x') # Removes scientific notation
plt.show()

# --- VISUALIZATION 2: CORRELATION HEATMAP ---
plt.figure()
# Filter only numeric columns for correlation
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Figure 4.2: Feature Correlation Heatmap')
plt.show()

# --- VISUALIZATION 3: LOCATION VS PRICE (INTERACTIVE PLOTLY) ---
# This opens in your browser
fig = px.box(df, x="Location", y="Price", color="Location",
             title="Figure 4.3: Interactive Price Variation by Neighborhood",
             labels={"Price": "Price (KSh)", "Location": "Area"})
fig.show()

# --- VISUALIZATION 4: SIZE VS PRICE REGRESSION ---
plt.figure()
sns.regplot(x='Size_sqm', y='Price', data=df, 
            scatter_kws={'alpha':0.5, 'color':'teal'}, 
            line_kws={'color':'red'})
plt.title('Figure 4.4: Market Reliability - Size (sqm) vs Price')
plt.xlabel('Size in Square Meters')
plt.ylabel('Price (KSh)')
plt.ticklabel_format(style='plain', axis='y')
plt.show()

print("\n--- Visualizations Complete ---")
print("You can now right-click and 'Save Image' ")