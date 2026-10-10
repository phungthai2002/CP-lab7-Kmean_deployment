# Customer Segmentation with K-Means Clustering

A machine learning project that applies K-Means clustering to segment users based on their Instagram visit score and spending rank.

The project includes exploratory data analysis, feature scaling, cluster selection using the Elbow Method, visualization of customer segments, and a Flask interface for assigning new users to existing clusters.

## Project Overview

The objective is to group users with similar behavioral patterns using two features:

- Instagram visit score
- Spending rank

The model assigns each user to one of five clusters. Cluster labels are numeric identifiers, so their meaning should be interpreted by examining the feature values and cluster centroids.

## Dataset

The project uses a dataset containing 2,600 user records with the following columns:

| Column | Description |
| --- | --- |
| `User ID` | Unique user identifier |
| `Instagram visit score` | User's Instagram visit score |
| `Spending_rank(0 to 100)` | User's spending rank |

The dataset is stored in:

```text
dataset.csv
```

## Methodology

1. Load and clean the dataset using pandas.
2. Select `VisitScore` and `SpendingRank` as clustering features.
3. Standardize the features using `StandardScaler`.
4. Test different values of `K` using the Elbow Method.
5. Select five clusters for the final model.
6. Train a K-Means model with `random_state=42`.
7. Visualize the clusters and their centroids.
8. Use the trained pipeline to assign new users to a cluster.

The saved model consists of:

```text
StandardScaler → KMeans(n_clusters=5)
```

## Results

The final model uses five clusters selected through Elbow Method analysis.

The training notebook reports:

- **Number of clusters:** 5
- **Inertia:** approximately 364.87
- **Silhouette score:** approximately 0.62

The results are visualized using scatter plots that show user groups and cluster centroids.

## Flask Interface

The project includes a simple Flask interface where users can enter:

- Visit score
- Spending rank

The application then:

1. Loads the saved K-Means pipeline.
2. Predicts the user's cluster.
3. Displays the user together with the existing clusters.
4. Shows the cluster centroids in a visualization.

## Additional K-Means Implementation

The repository also contains `KMeans_train.ipynb`, which implements K-Means from scratch using NumPy.

This notebook explores:

- Centroid initialization
- Assignment and update steps
- Euclidean distance calculation
- Convergence checking
- Inertia calculation
- The Elbow Method
- Sensitivity to initialization
- Outlier effects
- Clustering with synthetic and Iris datasets

## Technology Stack

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- Flask
- Docker

## Repository Structure

| File | Description |
| --- | --- |
| `dataset.csv` | User behavior dataset |
| `train.ipynb` | Data analysis and K-Means modelling workflow |
| `KMeans_train.ipynb` | Custom K-Means implementation and experiments |
| `model.pkl` | Saved StandardScaler and K-Means pipeline |
| `app.py` | Flask application for cluster assignment and visualization |
| `templates/index.html` | User input interface |
| `requirements.txt` | Python dependencies |
| `dockerfile` | Docker configuration |

## Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
python app.py
```

The application will be available at:

```text
http://localhost:5000
```

## Key Learning Outcomes

This project demonstrates how to:

- Apply unsupervised learning for customer segmentation
- Select the number of clusters using the Elbow Method
- Scale features before distance-based modelling
- Visualize clusters and centroids
- Implement K-Means from scratch
- Save and reuse a machine learning pipeline
- Build a simple interactive clustering application

## Author

[Phung Van Thai](https://github.com/phungthai2002)
