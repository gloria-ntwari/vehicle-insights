import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


_GEOJSON_PATH = "dummy-data/rwanda_districts.geojson"


def dataset_exploration(df):
    return df.head().to_html(
        classes="table table-bordered table-striped table-sm",
        float_format="%.2f",
        justify="center",
        index=False,
    )


def data_exploration(df):
    return df.describe().to_html(
        classes="table table-bordered table-striped table-sm",
        float_format="%.2f",
        justify="center",
    )


def rwanda_map_chart(df):
    geojson = json.load(open(_GEOJSON_PATH))

    # Count clients per district
    counts = df.groupby("district").size().reset_index(name="clients")

    # Map
    fig = px.choropleth(
        counts,
        geojson=geojson,
        locations="district",
        featureidkey="properties.NAME_2",
        color="clients",
        color_continuous_scale="Greens",
        title="Vehicle Clients per District — Rwanda"
    )

    fig.update_geos(fitbounds="locations", visible=False)

    # Get district centroids
    centroids = []
    for f in geojson["features"]:
        coords = f["geometry"]["coordinates"]
        coords = coords[0] if f["geometry"]["type"] == "Polygon" else coords[0][0]

        lon = sum(c[0] for c in coords) / len(coords)
        lat = sum(c[1] for c in coords) / len(coords)

        centroids.append({"district": f["properties"]["NAME_2"], "lon": lon, "lat": lat})

    centroids = pd.DataFrame(centroids).merge(counts, on="district", how="left").fillna(0)

    # District labels
    fig.add_trace(go.Scattergeo(
        lon=centroids.lon,
        lat=centroids.lat,
        text=centroids.apply(lambda r: f"{r.district}<br>{int(r.clients)}", axis=1),
        mode="text",
        showlegend=False
    ))

    fig.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0))

    return fig.to_html(full_html=False, include_plotlyjs=True)
