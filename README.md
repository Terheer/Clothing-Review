# Finding unhappy customers in clothing reviews

A model that reads only the words of a clothing review and finds the customers who would not recommend what they bought.

| On 4,527 unseen reviews | Always "happy" | Logistic regression | DistilBERT |
|---|---|---|---|
| Unhappy reviews found (recall) | 0% | 83% | **86%** |
| Flags that are right (precision) | none flagged | 74% | **77%** |
| Accuracy | 82% | 92% | 93% |

**Main finding:** poor quality and an unflattering shape are the complaints that go with a bad verdict. Wrong size is common, but often forgiven.

![How common and how damaging each complaint is](images/complaints.png)

## What is here

| Folder | Contents |
|---|---|
| `notebooks/` | 01 clean and explore, 02 baseline, 03 mistakes and complaints, 04 DistilBERT comparison (each also as a web page) |
| `src/` | `train_distilbert.py` trains the language model, `export_demo.py` prepares the model for the demo |
| `demo/` | Open `index.html` in a browser: type a review and see the score and the words behind it |
| `data/` | Clean reviews, the train/test split and the test predictions |
| `models/` | The trained models |

## Run it

1. `pip install -r requirements.txt`
2. Put `Womens Clothing E-Commerce Reviews.csv` in a folder named `Womens Clothing` next to this project folder.
3. Run the notebooks in order. Before notebook 04, run `python src/train_distilbert.py --out models/distilbert` (36 minutes on 4 processor cores).
4. To rebuild the demo's model file, run `python src/export_demo.py`.

## Limits

- About 20% of the reviews are cut off near 500 characters, and a few labels look wrong.
- Three-star reviews are the hardest for both models: about a third are misjudged.
- DistilBERT was trained once, with standard settings.
- The data comes from one retailer, so results may differ elsewhere.

The trained DistilBERT model (268 MB) is not in this repository, because GitHub does not accept files over 100 MB. Step 3 recreates it.

The reviews come from the public Women's E-Commerce Clothing Reviews dataset.
