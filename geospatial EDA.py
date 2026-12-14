#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[3]:


import numpy as np
import seaborn as sns


# In[15]:


import matplotlib.pyplot as plt
sns.set(style="whitegrid")


# In[16]:


df = pd.read_csv('train(1)(train(1)).csv')


# In[17]:


df.info()


# In[18]:


df


# In[108]:


plt.figure(figsize=(7,6))
plt.scatter(df['long'], df['lat'], alpha=0.3, s=5)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Geographical Distribution of Properties")
plt.show()


# Geographic Sanity Check: Latitude–Longitude Distribution
# Why this plot?
# 
# Before performing any spatial analysis, it is necessary to verify that all properties lie within a consistent and realistic geographic region. This ensures that latitude and longitude values are valid and suitable for geospatial modeling.
# 
# What does this plot show?
# 
# The scatter plot of longitude versus latitude confirms that all properties are geographically concentrated within a single metropolitan region, with no anomalous or out-of-bound coordinates.
# 
# Insight gained
# 
# All properties lie within a coherent geographic boundary, validating the use of spatial analysis and satellite imagery for neighborhood-level modeling.

# In[34]:


price_bins = [0,100000, 300_000, 600_000, 1_000_000, df['price'].max()]
labels = ['very low','Low', 'Mid', 'High', 'Luxury']

df['price_band_custom'] = pd.cut(df['price'], bins=price_bins, labels=labels)


# In[46]:


import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=df,
    x='long',
    y='lat',
    hue='price_band_custom',   
    palette='tab10',
    alpha=0.6,
    s=20
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Spatial Distribution by Price Band")
plt.legend(title="Price Band")
plt.show()


# Spatial Distribution of Property Prices .
# 
# Why this plot?
# 
# This visualization helps identify whether property prices exhibit spatial clustering or random dispersion across the region.
# 
# What does this plot show?
# 
# Distinct clusters of high-priced and mid-priced , luxury properties emerge across different geographic zones, indicating strong location-dependent pricing behavior.
# 
# Insight gained
# 
# Property prices are not spatially uniform; instead, they form well-defined high- and low-value clusters, suggesting that location plays a significant role in valuation beyond structural features.

# In[53]:


plt.figure(figsize=(8,6))
scatter = plt.scatter(
    df['long'], df['lat'],
    c=np.log1p(df['price']),
    cmap='viridis',
    alpha=0.5,
    s=8
)
plt.colorbar(scatter, label="Log(Price)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Spatial Distribution of Log(Property Price)")
plt.show()


# Spatial Distribution of Log-Transformed Prices
# 
# Why this plot?
# 
# Raw prices are dominated by luxury outliers. Log transformation reduces this dominance and reveals underlying spatial trends more clearly.
# 
# What does this plot show?
# 
# After log transformation, smooth gradients of price emerge across space, indicating systematic neighborhood-level effects rather than isolated anomalies.
# 
# Insight gained
# 
# The presence of smooth spatial gradients in log(price) indicates that neighborhood effects influence pricing in a structured and continuous manner.

# In[19]:


plt.figure(figsize=(8,6))
sns.kdeplot(
    x=df['long'],
    y=df['lat'],
    weights=df['price'],
    cmap="hot",
    fill=True,
    thresh=0.05
)
plt.title("Spatial Price Heatmap (Latitude–Longitude)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()


# Seaborn Spatial Price Density Heatmap
# 
# Why we plot:
# 
# This plot provides a smooth, static view of price concentration across space, making it easier to identify global spatial trends and present findings in a report-friendly format.
# 
# Price  as density weight
# 
#  Insight:
#  
# Distinct regions of high price density emerge, indicating strong spatial correlation in housing prices. The structured patterns suggest that geographic context significantly influences property value

# In[110]:


import folium
from folium.plugins import HeatMap

m = folium.Map(location=[df['lat'].mean(), df['long'].mean()], zoom_start=10)

heat_data = df[['lat', 'long', 'price']].values.tolist()

HeatMap(heat_data, radius=15).add_to(m)
m


# Folium Latitude–Longitude Price Heatmap
# 
# Why we plot:
# 
# Real estate prices are inherently location-dependent. This interactive heatmap helps visualize how property prices are distributed across geographic space and allows exploration of price variations at different zoom levels.
# 
# Insight gained
# 
# The visualization reveals clear high-price and low-price zones, showing that prices cluster geographically. This confirms that location plays a major role in valuation and that spatial patterns exist beyond tabular features.

# In[76]:


similar_size = df[
(df['sqft_living']>1600) & (df['sqft_living']<=2300)
]


# In[77]:


similar_size.shape


# In[82]:


plt.figure(figsize=(8,6))

sns.scatterplot(
    data=similar_size,
    x='long',
    y='lat',
    hue='price_band_custom',   
    palette='tab10',
    alpha=0.6,
    s=20
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Spatial Distribution by Price Band")
plt.legend(title="Price Band")
plt.show()


# AVG SIZE , Different Location Analysis
# 
# Why this plot?
# 
# To isolate the effect of location, we control for house size by selecting properties within a narrow living-area range.
# 
# What does this plot show?
# 
# Even among houses with similar square footage, prices vary substantially across different geographic locations.
# 
# Insight gained
# 
# Significant price variation exists among structurally similar houses, demonstrating that location-driven factors contribute independently to valuation.
# 
# This is direct evidence that tabular features alone are insufficient.

# In[83]:


zip_stats = (
    df.groupby('zipcode')['price']
      .agg(['mean', 'std', 'count'])
      .sort_values('std', ascending=False)
)


# In[84]:


zip_stats


# In[89]:


top_var_zips = zip_stats.head(10)

plt.figure(figsize=(9,5))
sns.barplot(
    x=top_var_zips.index.astype(str),
    y=top_var_zips['std']
)
plt.xticks(rotation=45)
plt.ylabel("Price Standard Deviation")
plt.xlabel("Zipcode")
plt.title("Top 10 Zipcodes by Price Variance")
plt.show()


# Zipcode-Level Price Variability
# 
# Why this plot?
# 
# Zipcodes are often used as location proxies in tabular models. This analysis tests whether zipcode alone adequately captures spatial price variation.
# 
# What does this plot show?
# 
# Certain zipcodes exhibit very high price variance, indicating that properties within the same zipcode can have vastly different prices.
# 
# Insight gained
# 
# High price dispersion within the same zipcode suggests that administrative boundaries fail to capture micro-neighborhood characteristics affecting valuation.

# In[90]:


df['price_per_sqft'] = df['price'] / df['sqft_living']


# In[91]:


plt.figure(figsize=(8,6))
scatter = plt.scatter(
    df['long'], df['lat'],
    c=df['price_per_sqft'],
    cmap='magma',
    alpha=0.6,
    s=8
)
plt.colorbar(scatter, label="Price per Sqft")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Spatial Distribution of Price per Sqft")
plt.show()


# Spatial Distribution of Price per Square Foot
# 
# Why this plot?
# 
# Price per square foot normalizes for house size, allowing us to observe pure location-based valuation effects.
# 
# What does this plot show?
# 
# Clear spatial patterns emerge, with some areas consistently exhibiting lower price per square foot regardless of property size.
# 
# Insight gained
# 
# Location-specific premiums exist independently of house size, reinforcing the importance of neighborhood desirability in pricing.

# In[99]:


plt.figure(figsize=(8,6))
plt.scatter(
    df[df['waterfront'] == 0]['long'],
    df[df['waterfront'] == 0]['lat'],
    alpha=0.3,
    s=6,
    label="Non-Waterfront"
)

plt.scatter(
    df[df['waterfront'] == 1]['long'],
    df[df['waterfront'] == 1]['lat'],
    alpha=0.9,
    s=20,
    color='red',
    label="Waterfront"
)



plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Spatial Distribution of Waterfront Properties")
plt.legend()
plt.show()


# Spatial Distribution of Waterfront Properties\
# 
# Why this plot?
# 
# The waterfront variable is binary and may not fully capture proximity effects. Spatial visualization helps identify how waterfront amenities influence surrounding properties.
# 
# What does this plot show?
# 
# Waterfront properties cluster in specific high-value zones, and nearby non-waterfront properties also tend to benefit from proximity.
# 
# Insight gained
# 
# Environmental amenities exert spatial spillover effects that are not adequately represented by binary tabular indicators.

# In[103]:


plt.figure(figsize=(8,6))

sns.scatterplot(
    data=df,
    x='long',
    y='lat',
    hue='view',   
    palette='tab10',
    alpha=0.6,
    s=20
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Spatial Distribution by view")
plt.legend(title="Price Band")
plt.show()


# Spatial Distribution of View Quality
# Why this plot?
# 
# View quality is an ordinal feature that reflects visual surroundings. Mapping it spatially helps understand how visual context influences valuation.
# 
# What does this plot show?
# 
# Higher view scores are concentrated in premium geographic zones at boundaries, often overlapping with high-price clusters.
# 
# Insight gained
# 
# Visual surroundings contribute significantly to property valuation and operate at a neighborhood level rather than a property level.

# RESULT

# Geospatial analysis reveals strong location-dependent price patterns at a resolution finer than zipcode-level aggregation. Even among properties with similar structural characteristics, substantial price variation exists across space. These micro-neighborhood effects—driven by factors such as greenery, road networks, and urban density—are inherently visual and motivate the integration of satellite imagery into the valuation framework.
# 

# ### Key EDA Takeaways
# - Structural features explain baseline pricing but leave substantial residual variance
# - Location exhibits strong micro-level effects beyond zipcode aggregation
# - Similar houses show widely different prices based solely on surroundings
# - Visual neighborhood context is essential for accurate valuation
# 

# In[ ]:




