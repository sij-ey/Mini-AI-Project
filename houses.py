import pandas as pd
import numpy as np

# Set seed for reproducibility (as per project guidelines)
np.random.seed(42)

# Define neighborhoods and their base characteristics
neighborhoods = {
    'Karen': {'base': 80000000, 'sqm_rate': 150000, 'gated_premium': 15000000},
    'Runda': {'base': 90000000, 'sqm_rate': 180000, 'gated_premium': 20000000},
    'Westlands': {'base': 35000000, 'sqm_rate': 120000, 'gated_premium': 10000000},
    'Ruaka': {'base': 8000000, 'sqm_rate': 65000, 'gated_premium': 2000000},
    'Syokimau': {'base': 7000000, 'sqm_rate': 55000, 'gated_premium': 1500000},
    'Langata': {'base': 15000000, 'sqm_rate': 85000, 'gated_premium': 3000000},
    'Kilimani': {'base': 12000000, 'sqm_rate': 100000, 'gated_premium': 4000000}
}

data = []
for _ in range(500):
    loc = np.random.choice(list(neighborhoods.keys()))
    stats = neighborhoods[loc]
    
    # Generate realistic features
    is_luxury = loc in ['Karen', 'Runda', 'Westlands']
    size = np.random.randint(300, 800) if is_luxury else np.random.randint(80, 250)
    bedrooms = np.random.randint(4, 7) if is_luxury else np.random.randint(2, 5)
    bathrooms = bedrooms if np.random.rand() > 0.3 else bedrooms - 1
    gated = np.random.choice([0, 1], p=[0.2, 0.8])
    
    # Calculate Price with some random market noise
    price = stats['base'] + (size * stats['sqm_rate']) + (gated * stats['gated_premium'])
    price += np.random.normal(0, price * 0.05) # 5% market fluctuation
    
    data.append([loc, size, bedrooms, bathrooms, gated, int(price)])

df = pd.DataFrame(data, columns=['Location', 'Size_sqm', 'Bedrooms', 'Bathrooms', 'Gated_Community', 'Price'])

# Save to CSV
df.to_csv('nairobi_houses.csv', index=False)
print("nairobi_houses.csv created with 500 records!")