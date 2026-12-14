#!/usr/bin/env python
# coding: utf-8

# 1. Objective
# 2. Data Overview
# 3. Univariate Analysis
# 4. Bivariate Analysis
# 5. Feature Engineering
# 6. Key Insights

# In[ ]:


OBJECTIVE = 


# DATA OVERVIEW =
# The training dataset consists of 16,209 residential properties, each described using structural, quality-related, temporal, and spatial attributes. The target variable is property price, which represents the market transaction value. No missing values are observed, indicating a well-curated dataset suitable for downstream modeling.
# 

# import pandas as pd
# import numpy as np
# import seaborn as sns

# In[3]:


df=pd.read_csv('train(1)(train(1)).csv')


# In[4]:


df


# The features include:
# 
# Structural attributes:   bedrooms, bathrooms, living area, lot size, floors
# 
# Quality indicators:   grade, condition, view, waterfront
# 
# Temporal variables:   year built, year renovated
# 
# Spatial indicators:   latitude, longitude, zipcode

# Shape of dataset
# 
# Column names
# 
# Data types
# 
# Missing values
# 
# Duplicate row

# In[5]:


df.info()


# In[6]:


# no missing value


# In[9]:


df.shape


# In[17]:


df.dtypes


# In[18]:


df.nunique()


# In[19]:


missing_percent = df.isnull().mean() * 100
missing_percent


# In[88]:


## list all duplicate ids
duplicate = df['id'].value_counts()
duplicate = duplicate[duplicate > 1].index
duplicate


# The dataset contains structured housing attributes including size, quality, and location indicators. Missing values are no present  and primarily associated with renovation-related variables which is expected since many properties were never renovated

# In[118]:


df['price'].sort_values(ascending=False)


# In[ ]:





# Univariate Analysis

# In[92]:


import matplotlib.pyplot as plt


# In[138]:


df['price'].hist(bins=30, figsize=(8,5))
plt.xlim(200_000, 2_000_000)
plt.ticklabel_format(style='plain', axis='x' )
plt.xlim(0 ,)
plt.xlabel('Price')
plt.ylabel('Frequency')
plt.title('Price Distribution')
plt.show()


# In[192]:


np.log(df['price']).plot(kind='hist', bins=30 , color='green')
plt.xlim(11.5, 16)
plt.xlabel('log(price)')
plt.title('log(price) distribution')
plt.show()


# In[194]:


boxplot =sns.boxplot(df['price'])
plt.title('outliers of price')


# In[196]:


sns.kdeplot(df['price'])
plt.xlabel('Price')
plt.title('skewness of price')
plt.show()


# -RIGHT SKEWED PRICE DISTRIBUTION 
# -presence of outliers
# -House prices exhibit a strong right skew, indicating the presence of high-value luxury properties. A log transformation of price is 
#  therefore justified to stabilize variance and improve regression performance

# In[ ]:





# | Feature     | Plot      | Why                   |
# | ----------- | --------- | --------------------- |
# | bedrooms    | countplot | Family size indicator |
# | bathrooms   | histogram | Luxury signal         |
# | floors      | countplot | Design complexity     |
# | condition   | countplot | Maintenance quality   |
# | grade       | countplot | Construction quality  |
# | sqft_living | histogram | Primary size metric   |
# | sqft_lot    | histogram | Land value proxy      |
# 

# In[200]:


sns.countplot(x='bedrooms' , data = df)
plt.title('bathrooms frequency')


# In[201]:


piechart = df['bathrooms'].value_counts().plot(kind='pie' , )
plt.title('bathrooms frequency')


# In[203]:


sns.countplot(x='floors' , data = df)
plt.title('Floor distribution')


# In[205]:


sns.countplot(x='condition' , data = df , color= 'red')


# In[206]:


sns.countplot(x='grade' , data = df , color ='pink')


# In[170]:


df['sqft_living'].hist(bins=30, figsize=(8,5))

plt.xlim(0, 8000)
plt.xlabel('sqft_living')
plt.ylabel('Frequency')
plt.title('sqft_distribution')
plt.show()


# In[180]:


df['sqft_lot'].hist(bins=30, figsize=(8,5) , color = 'orange')
plt.ticklabel_format(style='plain', axis='x' )
plt.xlim(0 , 400000)

plt.xlabel('sqft_lot')
plt.ylabel('Frequency')
plt.title('sqft_lot distribution')
plt.show()


# In[181]:


sns.kdeplot(df['sqft_lot'])
plt.xlabel('sqft_lot')
plt.show()


# What you learn
# 
# Most houses cluster in mid-range configurations
# 
# Extremely large homes are rare but valuable
# 
# Report insight
# 
# The dataset is dominated by mid-sized residential properties, while large houses form a small fraction but significantly influence price variability.

# BIVARIATE ANALYSIS

# In[212]:


df['price'].hist(bins=30, figsize=(8,5))
plt.xlim(200_000, 2_000_000)
plt.ticklabel_format(style='plain', axis='x' )
plt.xlim(0 ,)
plt.xlabel('Price')
plt.ylabel('Frequency')
plt.title('Price Distribution')
plt.show()


# In[ ]:


# relation b/w facors


# In[ ]:





# In[ ]:





# In[287]:


price_bins = [0,100000, 300_000, 600_000, 1_000_000, df['price'].max()]
labels = ['very low','Low', 'Mid', 'High', 'Luxury']

df['price_band_custom'] = pd.cut(df['price'], bins=price_bins, labels=labels)


# sns.pairplot(
#     df,
#     vars=['sqft_living','sqft_lot','sqft_above','sqft_basement'],
#     hue='price_band_custom',
#     corner=True
# )
# plt.show()
# 

# In[ ]:





# In[293]:


df_raw = pd.read_csv('train(1)(train(1)).csv')
df = df_raw.copy()


# In[318]:


df


# In[319]:


price_bins = [0,100000, 300_000, 600_000, 1_000_000, df['price'].max()]
labels = ['very low','Low', 'Mid', 'High', 'Luxury']

df['price_band_custom'] = pd.cut(df['price'], bins=price_bins, labels=labels)


# | House Category | Count |
# | -------------- | ----- |
# | Mid            | 8139  |
# | High           | 3575  |
# | Low            | 3402  |
# | Luxury         | 1070  |
# | Very Low       | 23    |
# 

# In[320]:


plt.figure(figsize=(8,5))
sns.scatterplot(x='sqft_living', y='price', data=df, alpha=0.3 ,hue='price_band_custom')
plt.title('Price vs Living Area')
plt.xlabel('Sqft Living')
plt.ylabel('Price')
plt.show()


# In[ ]:





# In[299]:


plt.figure(figsize=(8,5))
sns.regplot(x='sqft_living', y='price', data=df,
            scatter_kws={'alpha':0.2}, line_kws={'color':'red'} )
plt.title('Price vs Living Area with Trend')
plt.show()


# In[310]:


plt.figure(figsize=(8,5))
sns.scatterplot(
    x='sqft_living',
    y=np.log1p(df['price']),
    data=df,
    alpha=0.3, hue='price_band_custom'
)

plt.title('Log(Price) vs Living Area')
plt.xlabel('Sqft Living')
plt.ylabel('Log(Price)')
plt.show()


# Living area exhibits the strongest positive relationship with price. Log transformation stabilizes variance and reveals a more linear relationship

# In[311]:


plt.figure(figsize=(8,5))
sns.scatterplot(x='sqft_above', y='price', data=df, alpha=0.3 , hue='price_band_custom')
plt.title('Price vs Sqft Above Ground')
plt.show()


# In[306]:


plt.figure(figsize=(8,5))
sns.scatterplot(x='sqft_basement', y='price', data=df, alpha=0.3 ,hue='price_band_custom')
plt.title('Price vs Sqft Basement')
plt.show()


# Above-ground living area contributes more strongly to price than basement space, indicating buyer preference for usable living space

# In[307]:


plt.figure(figsize=(8,5))
sns.scatterplot(x='sqft_lot', y='price', data=df, alpha=0.3 ,hue='price_band_custom')
plt.title('Price vs Lot Size')
plt.xlabel('Sqft Lot')
plt.ylabel('Price')
plt.show()


#  Lot size alone shows weak correlation with price, suggesting neighborhood context and land use patterns matter more than raw land area.

# In[268]:


plt.figure(figsize=(8,5))
sns.boxplot(x='bedrooms', y='price', data=df)
plt.title('Price vs Bedrooms')
plt.show()


# Price increases with bedroom count initially but shows diminishing returns beyond typical family sizes.

# In[269]:


plt.figure(figsize=(8,5))
sns.boxplot(x='bathrooms', y='price', data=df)
plt.title('Price vs Bathrooms')
plt.show()


# Bathrooms exhibit a stronger influence on price than bedrooms, reflecting their role as a luxury and comfort indicator

# In[270]:


plt.figure(figsize=(8,5))
sns.boxplot(x='grade', y='price', data=df)
plt.title('Price vs Construction Grade')
plt.show()


# Construction grade shows a clear monotonic relationship with price, making it one of the strongest predictors

# plt.figure(figsize=(8,5))
# sns.boxplot(x='condition', y='price', data=df)
# plt.title('Price vs Condition')
# plt.show()
# 

# In[ ]:


Property condition affects price, but less strongly than construction grade, indicating long-term quality outweighs maintenance


# In[272]:


plt.figure(figsize=(6,5))
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price vs Waterfront')
plt.xticks([0,1], ['No Waterfront','Waterfront'])
plt.show()


# Waterfront properties command a substantial premium, highlighting the economic value of environmental amenities.

# In[273]:


plt.figure(figsize=(8,5))
sns.boxplot(x='view', y='price', data=df)
plt.title('Price vs View Quality')
plt.show()


# Better scenic views are associated with systematically higher prices, reinforcing the importance of visual surroundings.

# In[ ]:


derived features


# In[275]:


df['sale_year'] = pd.to_datetime(df['date']).dt.year
df['house_age'] = df['sale_year'] - df['yr_built']
df['renovated'] = df['yr_renovated'] > 0
df['price_per_sqft'] = df['price'] / df['sqft_living']


# In[279]:


df[['sale_year' ,'house_age', 'renovated' ,'price_per_sqft']]


# In[276]:


plt.figure(figsize=(8,5))
sns.scatterplot(x='house_age', y='price', data=df, alpha=0.3)
plt.title('Price vs House Age')
plt.show()


# Newer houses generally command higher prices, though renovations partially offset age-related depreciation

# In[284]:


plt.figure(figsize=(6,5))
sns.boxplot(x='renovated', y='price', data=df)
plt.xticks([0,1], ['Not Renovated','Renovated'])
plt.title('Price vs Renovation Status')
plt.show()


# Renovated properties consistently sell at higher prices, validating renovation as a value-restoring investment

# In[285]:


plt.figure(figsize=(8,5))
sns.histplot(df['price_per_sqft'], bins=50, kde=True)
plt.title('Distribution of Price per Sqft')
plt.show()


# Price per square foot reveals substantial variability, indicating that location and neighborhood context play a major role beyond structural attributes

# Despite strong correlations between property price and structural attributes such as living area, grade, and room configuration, a significant portion of price variance remains unexplained among properties with similar characteristics.
# 
# Houses with comparable size, construction quality, and renovation status often exhibit substantially different market values, indicating the presence of latent factors not captured by tabular features alone.

# Lot size shows weak and highly dispersed correlation with price, demonstrating that land area alone is an insufficient proxy for land value.
# 
# This suggests that the economic value of land is strongly influenced by its surrounding context—such as neighboring developments, green spaces, and infrastructure—which cannot be inferred from numerical features alone.

# Binary and ordinal amenity indicators such as “waterfront” and “view” provide only coarse representations of environmental desirability.
# 
# They fail to capture gradations in proximity, visibility, and neighborhood composition, motivating the need for richer visual representations of the built environme

# Neighborhood-level factors such as urban density, greenery, road connectivity, and surrounding land use patterns play a critical role in property valuation.
# 
# These factors lack explicit numerical representation in the dataset and are more naturally captured through satellite imagery, motivating a multimodal learning approach.

# The limitations of tabular features in capturing neighborhood context and visual amenities necessitate the use of a multimodal regression framework that integrates satellite imagery with structured data.
# 
# By combining numerical attributes with visual embeddings, the model can learn latent environmental features that explain residual price variance and improve predictive accuracy.

# In[ ]:




