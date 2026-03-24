from flask import Flask, render_template, request
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64
import numpy as np

app = Flask(__name__)

# Load model
with open("model.pkl", "rb") as f:
    pipeline = pickle.load(f)

def create_plot(X, labels, centroids, new_point=None):
    plt.figure()

    unique_clusters = np.unique(labels)

    # Vẽ từng cluster riêng để có label
    for cluster in unique_clusters:
        cluster_points = X[labels == cluster]
        plt.scatter(cluster_points[:, 0],
                    cluster_points[:, 1],
                    label=f'Cluster {cluster}',
                    alpha=0.5)

    # Centroids
    plt.scatter(centroids[:, 0],
                centroids[:, 1],
                c='black',
                s=200,
                marker='X',
                label='Centroids')

    # Điểm mới
    if new_point is not None:
        plt.scatter(new_point[0],
                    new_point[1],
                    c='red',
                    s=150,
                    marker='o',
                    label='New Data')

    plt.legend()
    plt.title("KMeans Clustering with Labels")

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)

    img = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()

    return img

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    visit = float(request.form["VisitScore"])
    spend = float(request.form["SpendingRank"])

    df = pd.read_csv("dataset.csv")
    df.columns = df.columns.str.strip()

    # rename nếu cần
    df = df.rename(columns={
        'Instagram visit score': 'VisitScore',
        'Spending_rank(0 to 100)': 'SpendingRank'
    })

    X = df[['VisitScore', 'SpendingRank']].values

    # predict data cũ
    labels = pipeline.predict(X)

    # predict điểm mới
    new_data = np.array([[visit, spend]])
    new_cluster = pipeline.predict(new_data)[0]

    # lấy centroid
    scaler = pipeline.named_steps['scaler']
    kmeans = pipeline.named_steps['kmeans']
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)

    # tạo plot
    plot = create_plot(X, labels, centroids, new_point=[visit, spend])

    return render_template("index.html",
                           plot=plot,
                           cluster=new_cluster,
                           visit=visit,
                           spend=spend)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)