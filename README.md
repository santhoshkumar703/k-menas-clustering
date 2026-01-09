# k-menas-clustering
Create a K-means clustering algorithm to group customers of a retail store based on their purchase history
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.cluster import KMeans
DATA COLLECTION & ANALYSIS

## loading the data frame csv file to pandas data frame
customer_data=pd.read_csv('/content/Mall_Customers.csv')
customer_data.head()


# how many rows and columns in this data file
customer_data.shape

# geting some information about data set
customer_data.info()

# checking for missing values
customer_data.isnull().sum()

choosing annual column spending score column

X_customer=customer_data.iloc[:,[3,4]].values
print(X_customer)

choosing th number of cluster

within clusters sum of squares


## finding wcss value for differnent number of cluster
wcss=[]
for i in range(1,11):
  kmeans=KMeans(n_clusters=i,init='k-means++',random_state=42)
  kmeans.fit(X_customer)
  wcss.append(kmeans.inertia_)


#find elbow graph
sns.set()
plt.plot(range(1,11),wcss)
plt.title("the elbow point graph")
plt.xlabel("number of cluster")
plt.ylabel("wcss")
plt.show()

optimum number of cluster =5

Training the k-means clustering model



kmeans=KMeans(n_clusters=5, init="k-means++" ,random_state=0)
Y_kmeans=kmeans.fit_predict(X_customer)
print(Y_kmeans)

visualizing the all clusters

#plotting all clusters ans their centroids
plt.figure(figsize=(8,8))
plt.scatter(X_customer[Y_kmeans==0,0],X_customer[Y_kmeans==0,1],s=50,c="green",label="cluster1")



# plot the centroids
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=100,c="red",label="centroid")
plt.title("customer clusters")
plt.xlabel("annual income")
plt.ylabel("spending score")
plt.show()


