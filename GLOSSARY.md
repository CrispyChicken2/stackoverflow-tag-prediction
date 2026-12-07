# Glossary

**Post**: one Stack Overflow question, identified by its post id. Only its **Title** is known.

**Title**: the short text of a Post (about 47 characters on average). The only input the models see.

**Tag**: a topic label attached to a Post (for example `c#`, `php`, `jquery`). A Post has 1 to 5 Tags, in order.

**Primary tag**: the first Tag of a Post (tag position 0). It is the thing the models predict.
_Avoid_: "main tag", "label" when talking about the data.

**Class**: a Primary tag kept for training because it is the Primary tag of at least 30 Posts. Posts whose Primary tag is not a Class are left out.

**ML model**: the classical machine learning model (TF-IDF + Logistic Regression).

**DL model**: the deep learning model (fine-tuned BERT).
