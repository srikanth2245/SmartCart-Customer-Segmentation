# How to explain SmartCart

## 30-second walkthrough
I wanted to find groups with different shopping habits so a retail team could test relevant offers. I compared three clustering algorithms on 2,240 customers. I chose three groups because deal buyers had about 16 purchases and 5.55 deal purchases on average. High spenders had about 19 purchases but only 1.43 deal purchases. A blanket discount might waste margin. The dashboard lets a team explore the groups and score a new CSV.

## What changed from the original notebook?
The notebook used demographics and campaign response alongside purchasing behavior. Its first three components explained roughly 45% of variance. The new model asks a narrower question about behavior. It excludes age, income, household status and campaign response. Missing incomes and implausible birth years no longer require removing customers. All five input features were complete across 2,240 rows. The two variance percentages describe different feature sets.

## What does RFM mean?
Recency is days since the last purchase. Frequency adds web, store and catalog purchase counts. Monetary value sums six spending columns. Deal purchases can overlap channels, so adding them to frequency could double count. Deals and monthly web visits are two extra inputs. These are aggregate records, not transaction histories.

## Why scale and use PCA?
Without scaling, spending could dominate distance. StandardScaler centers each input and divides by its standard deviation. PCA rotates these five inputs into four components retaining 96.8% of the variance. Both 90% and 95% thresholds selected four dimensions. The 45 settings include these duplicates. PCA is optional and the full-space comparison is included.

## How did you choose?
I tried K-Means, Ward hierarchical clustering and Gaussian mixtures for 2 through 6 clusters. Silhouette compares how close each customer is to its group versus the nearest other group. At 95% PCA, three-group K-Means scored 0.3543 versus 0.3533 for two. This tiny gap does not prove three is optimal. Calinski–Harabasz favored two in that comparison. I chose three for the distinct deal pattern and easy assignment of new customers to the nearest centroid. Ward has no native predict method. The names are interpretations of group means.

## Can you claim 96.7% accuracy?
No. There are no true segment labels. I refitted the pipeline on ten random 80% samples and compared assignments on all original rows to the full fit. Mean adjusted Rand index was 0.967 (range 0.920 to 0.990). This checks agreement despite arbitrary cluster numbering. Overlapping samples do not establish future performance. Moderate silhouette indicates overlap even with stable assignments.

## How would you demonstrate impact?
Within deal buyers, randomly assign a coupon or the usual offer. Keep timing consistent and measure incremental profit per assigned customer after discounts and campaign costs. Track unsubscribes. Historical response cannot answer this causal question. No uplift or revenue improvement is claimed.

## Resume bullet to adapt after reproducing
Segmented 2,240 customers using RFM and engagement features, compared K-Means, Ward and Gaussian mixtures, and built a Streamlit dashboard for single and batch scoring with CSV export.

## Practice
Run the tests, explain how one row becomes five features, change the example values, and show the two versus three cluster tradeoff. Credit the original course and describe the help you used accurately.
