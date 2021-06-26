## What is [Natural Language Processing (NLP)](https://en.wikipedia.org/wiki/Natural_language_processing)?

<img src="https://image.ibb.co/kkaABL/NLP-768x356.png" width="450" height="auto" />

(Source: [Malcom Ridgers et., 2020](https://www.kdnuggets.com/2020/08/natural-language-processing-changing-data-analytics.html))

Natural Language Processing (NLP) is a subfield of [linguistics](https://en.wikipedia.org/wiki/Linguistics), [computer science](https://en.wikipedia.org/wiki/Computer_science), and [artificial intelligence](https://en.wikipedia.org/wiki/Artificial_intelligence) with a specific goal of making a computer capable of "understanding" (processing and analyzing) large amounts of natural language data (e.g. documents and their contextual nuances of language in it), so that information and insights can be accurately extracted which can be categorized and organized. For example, it learn and understand the insights or information in a human speech or text.

Some of the common tasks in NLP are,

- [Optical Character Recognition](https://en.wikipedia.org/wiki/Optical_character_recognition): Converts printed/handwritten text from images or documents into machine-encoded text.
- [Speech Recognition](https://en.wikipedia.org/wiki/Speech_recognition): Determines the textual representation of the speech.
- [Speech Synthesis](https://en.wikipedia.org/wiki/Speech_segmentation): Converts text to speech (which is a reverse of Speech Recognition).
- [Word Segmentation (Tokenization)](https://en.wikipedia.org/wiki/Word_segmentation): Separate a chunk of continuous text into separate words.
- [Named Entity Recognition](https://en.wikipedia.org/wiki/Named_entity_recognition): Determine from the sentence to tag items/attributes in the text map to proper names such as people or places.
- [Sentiment Analysis](https://en.wikipedia.org/wiki/Sentiment_analysis): Extracts subjective information from set of documents or text to determine "polarity" about specific objects (e.g. online reviews in social media for marketing).

In general, anything involving parsing or intepreting using linguistics and ML is part of NLP.

### Subtopics & Components

<img src="https://cdn.business2community.com/wp-content/uploads/2021/06/Natural-Language-Generation.jpg" width="400" height="auto" />

(Source: [Mitul Makadia, 2021](https://www.business2community.com/business-intelligence/natural-language-generation-beyond-business-intelligence-02409578))

- **[Natural Language Understanding (NLU)](https://en.wikipedia.org/wiki/Natural-language_understanding)**: Technique where machine reads the given text, comprehends it and interprets a meaning (or information) out of it, like text-processing tasks such as text categorization, analyzing textual content, aggregating new information.
     - For example (of NER), a given sentence is,
       
       > the pomeranian dog, that has walked from its 1.5m owner Jason in the city of New York, is brown

       The output becomes categorized as,

       ```
       pet = {animal: dog, brown: color, pomeranian: breed, action: walking}
       owner = {height: 1.5m, name: Jason}
       location = {city: New York, country: United States}
       ```
     - Applications: [Machine translation](https://en.wikipedia.org/wiki/Machine_translation), [Automated reasoning](https://en.wikipedia.org/wiki/Automated_reasoning), [Text categorization](https://en.wikipedia.org/wiki/Text_categorization), [Question answering](https://en.wikipedia.org/wiki/Question_answering), [News gathering](https://medium.com/syncedreview/nlp-in-news-feeds-30f38809914e), [Large-scale content analysis](https://ocean.sagepub.com/blog/no-more-tradeoffs-the-era-of-big-data-content-analysis-has-come), [Voice-activation](https://en.wikipedia.org/wiki/Voice_user_interface).

- **[Natural Language Generation (NLG)](https://en.wikipedia.org/wiki/Natural-language_generation)**: Converts information from databases or semantic (language/logic) intents (e.g. generated tree to translate languge) into readable readable language, where it generates content in the form of text and speech based on whatever content is fed into it.
     - One example is the [The Pollen Forecase for Scotland system](https://www.aclweb.org/anthology/E06-2020/) that reports predicted pollen levels in different parts of Scotland based on given data,

       For July 1, 2005, the software produces:
      
       > Grass pollen levels for Friday have increased from the moderate to high levels of yesterday with values of around 6 to 7 across most parts of the country. However, in Northern areas, pollen levels will be moderate with values of 4.

       In constrant where the actual forecast (written by a human meteorologist) was:

       > Pollen counts are expected to remain high at level 6 over most of Scotland, and even level 7 in the south east. The only relief is in the Northern Isles and far northeast of mainland Scotland with medium levels of pollen count.

    - Application: [Data-to-Text systems](https://linkinghub.elsevier.com/retrieve/pii/S0004370205000998). 

### Key Components

- **[Named Entity Extraction (NER)](https://en.wikipedia.org/wiki/Named-entity_recognition)**: Identifies semantic relationships between 2 or more entities in a text which can be names, places, organizations.
    - [Types of extraction](https://cloud.google.com/natural-language/docs/analyzing-entities):
        1. Entity type: Person, place, organization etc.
        2. Salience: Importance or centrality of an entity on the scale of `0`-`1`.

- **[Syntactical Analysis (Parsing)](https://www.tutorialspoint.com/natural_language_processing/natural_language_processing_syntactic_analysis.htm)**: Decodes the syntax structure of the given sentence to understand the grammar and relationship between each words.
    - [For example](https://cloud.google.com/natural-language/docs/analyzing-syntax) is the [Phrase structure rules](https://en.wikipedia.org/wiki/Phrase_structure_rules),
      
      <img src="https://www.tutorialspoint.com/natural_language_processing/images/constituency_relation.jpg" width="400" height="auto" />
     
      (Source: [tutorialspoint.com, n.d.](https://www.tutorialspoint.com/natural_language_processing/natural_language_processing_syntactic_analysis.htm))
    
      - S: Sentence
      - D: Demonstrative
      - NP: Noun phrase
      - VP: Verb phrase
      - AP (optional): Adjective
      - PP (optional): Preposition 

- **[Semantic Analysis](https://en.wikipedia.org/wiki/Semantic_analysis_(linguistics))**: ("Semantic" means "related to meaning or logic") Seeks to understand natural language-the way humans communicate based on meaning and context, and get a sense of the implied meaning. It processes the logical structure of the sentences to identify the most relevant elements in the text and understand the topic discussed.
   - [For example](https://cloud.google.com/natural-language/docs/classifying-text), it understands that a tweet is talking about politics/economics even if it doesn't contain the actual words but contains related conceptual words (e.g. election, Democrat, speaker of the house, budget, tax, inflation).

- **[Sentiment Analysis](https://monkeylearn.com/sentiment-analysis/)**: Detects polarity (e.g. positive or negative opinion) in given sentences and try to understand the sentiment behind every sentence.
   - [Relies on factors](https://cloud.google.com/natural-language/docs/analyzing-sentiment):
        1. Polarity: Object with value from `-1` to `+1` to rate the sentiments of given sentence as negative or positive.
        2. Magnitude: Value of magnitude ranges from `0` to `∞` to signify the weight of assigned polarity.

   - In a nutshell, focuses on polarity (e.g. positive/negative/neutral) but also the feelings and emotions (e.g. angry/happy/sad) and intentions (e.g. interested/uninterested).

- **[Pragmatic Analysis](https://en.wikipedia.org/wiki/Pragmatics)**: Most complex part of the NLP analysis process, as it deals with outside word knowledge (e.g. external information apart from the existing documents/queries). It focuses re-interprets what was described to understand the actual context of the contents or meaning, and is intended to analyze statements in relation to preceding or succeeding statements (or even overall paragraph) to understand its meaning/context.
    - [For example](https://www.oreilly.com/library/view/python-natural-language/9781787121423/03d0bf64-f5c3-474a-904e-a4781b02606e.xhtml), in this sentence,
      > I designed the flower today. But didn’t have the right colors

      The commoun noun is "flowers" but the model decodes to what the person is trying to say as "not having the right colors", which requires the computer to look for the earlier statement to get the context right in the sentence.
    - In summary, it is attempting to find the actual meaning or context rather than the words in the sentence alone (e.g. "What time is it?" could be a question, or a sarcastic reprimanding of a teacher to a student for being late).

## Text Preprocessing

<img src="https://miro.medium.com/max/2048/1*pzjECYWP8WOWhwfCjebZVw.png" width="470" height="auto" />

(Source: [@pramodAIML, 2020](https://medium.com/predict/how-does-nlp-pre-processing-actually-work-8d097c179af1))


