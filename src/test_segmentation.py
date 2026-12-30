
import pandas as pd

from models.customer_segmentation import (
    perform_customer_segmentation
)

# Sample customer transactions for testing
data = pd.DataFrame({
    "CustomerID": [
        101, 101, 101,
        102, 102,
        103, 103, 103, 103,
        104, 104,
        105, 105, 105
    ],

    "InvoiceDate": pd.to_datetime([
        "2024-01-01", "2024-01-10", "2024-02-01",
        "2024-01-05", "2024-01-15",
        "2024-02-01", "2024-02-10",
        "2024-02-15", "2024-02-20",
        "2024-01-01", "2024-03-01",
        "2024-01-10", "2024-02-10", "2024-03-10"
    ]),

    "Revenue": [
        500, 700, 900,
        100, 150,
        300, 400, 500, 600,
        50, 75,
        800, 900, 1000
    ],

    "InvoiceNo": [
        "A1", "A2", "A3",
        "B1", "B2",
        "C1", "C2", "C3", "C4",
        "D1", "D2",
        "E1", "E2", "E3"
    ]
})

result = perform_customer_segmentation(data)

print("\nCUSTOMER SEGMENTATION RESULTS")
print(result)

print("\nSEGMENT SUMMARY")
print(result["Segment"].value_counts())
