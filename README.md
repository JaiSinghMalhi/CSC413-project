Introduction:

The model we created is a deep learning model called DistilBERT and we trained it on tweets to classify the emotion in the tweet. We will have a total of 13 emotion labels that our model can output, which are as follows: anger, boredom, empty, enthusiasm, fun, happiness, hate, love, neutral, relief, sadness, surprise, and worry. 

Model:
Our model has 66963469 parameters in total this came from the following:
30522 word embeddings each of size 768 and 512 positional embeddings each of size 768 then 2 embedding LayerNorm at size 768 each.Then for each transformer layer we have 4 matrices for attention each of size 768 x 768 + 768 and feed forward (768 x 3072 + 3072) + (3072 x 768 + 768) finally 2 LayerNorms at 2 x 768 each so all of that times 6 for 6 transformer layers. And then 768 x 768 + 768 for the preclassifier and then 768 x 13 + 13 for the classifier.

Here is an example of when the model performs as intended and gets the correct label: for the data “I feel better today. “ the model correctly identified the correct label as relief. However one example where the model picked a different label than what the data set labeled it was the following: “Leaving L.A. but had so much fun!” which the model labelled happiness and the data labelled it as fun.

Below is a figure of our model architecture that shows how a forward pass is computed:

![Model architecture](images/architecture.png)

Data:

Our data is about 40,000 labeled tweets that come from kaggle each of which can be labeled one of the 13 emotions detailed above. A key challenge is the uneven distribution of emotion categories. In the dataset, neutral has 8,638 tweets, while anger has only 110. A model may therefore favour common emotions and struggle with less frequent ones, even when its overall accuracy appears high. Tweets may contain abbreviations, misspellings, hashtags, and incomplete sentences. We will check for from missing values, and duplicate tweets. Our training/validation/test split was 70/15/15 and we ensured that the mix of emotions in each split is consistent with the mix of emotion in the whole dataset.

Training:

![Loss curves for all models](images/loss_all_models.png)

To evaluate performance, we tested four distinct configurations by manipulating two parameters: the class weighting strength (power 0, 0.5, and 1) and the number of trainable encoder layers (1 versus 6). The strength of the class weighting proved to have the most impact to performance. Implementing soft class weighting (power 0.5) improved the validation macro-F1 score from 0.197 to 0.232 without causing a significant drop in overall accuracy. Conversely, applying full class weighting (power 1) severely impacted overall accuracy, reducing it to 0.299. Adjusting model capacity by using six encoder layers instead of just one yielded no substantial gain (0.213 compared to 0.217 macro-F1). Based on achieving the highest validation macro-F1 score, we selected the configuration utilizing soft class weighting (power 0.5) alongside a single trainable layer. 

Results:

Our model ended off with about 37 percent accuracy which felt quite low until we looked a bit more in depth about why certain classifications would fail and we found that the model would miscategorize it with similar labels for example it would miscategorize love with happiness and it happened with fairly ambiguous examples as it we also would usually disagree with the label the data had and the model still made reasonable assignments most of the time so we split up the emotion labels in to 3 larger groups which were positive, negative and neutral and the accuracy went up to 63%. We conclude that the model did a satisfactory job solving the problem at hand because it is quite hard to label the data in the first place we believe emotion is a subjective quality that each person may label differently and the ultimately the author may have tried to convey a different emotion entirely.

Ethical considerations:

Text-based emotion classification allows for many uses that extend beyond the intention of this project. This could be deployed on students, employees or citizens to monitor for ’negative’ sentiments using a subset of our 13 emotional labels. Furthermore, deploying this style of classification model over a large set of a singular person’s written text may be used to build an emotional profile which nobody consented to when putting text onto the internet. This profile may be used for targeted advertising or more high-stake applications such as hiring, policing and insurance decisions.

Authors and work split:

| | Adem: Evaluation, experiments, training and report | Youssef: Data and analysis | Jai: training | Daniel: Evaluation, Report |
|---|---|---|---|---|
| Week 1 | Build training pipeline | Clean dataset, stratified split, class weights, share smaller tweet sample | Build training pipeline on smaller sample dataset | Start building test validation |
| Week 2 | Test multiple Experiments | Create data variants (e.g. merged rare emotions) | First DistilBERT training run | Report skeleton, analysis of first results |
| Week 3 | Test data variants and Error analysis and figures | Refine training (learning rate, etc.) | Hyperparameter search for both models | Error analysis and figures |
| Week 4 | Final Test Run, Last model behavior data | Write data section | Final run, test-set evaluation, timing | Assemble and edit final report |

*Table 2: Week-by-week division of work across team members.*



