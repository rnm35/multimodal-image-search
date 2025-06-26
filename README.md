[comment]: # (You may find the following markdown cheat sheet useful: https://www.markdownguide.org/cheat-sheet/. You may also consider using an online Markdown editor such as StackEdit or makeareadme.) 

## Project title: Reverse Image Search

### Student name: Manraj Sandhu

### Student email: mss49@student.le.ac.uk

### Project description: 
This project involves designing and developing a reverse image search engine as a web-based application. The system will allow users to upload an image and receive a textual description and/or a ranked list of visually similar images. The solution will leverage core concepts in computer vision and deep learning, with an emphasis on pre-trained convolutional neural networks for feature extraction, apply similarity search algorithms to retrieve related images from a dataset, and use modern web development practices. The system will be implemented with a clear focus on usability, performance, and scalability. This project integrates machine learning, computer vision, UX design, and full-stack development.

### List of requirements (objectives): 

[comment]: # (You can add as many additional bullet points as necessary by adding an additional hyphon symbol '-' at the end of each list) 

Essential:
- Implement a web application with image upload functionality.
- Implement a backend pipeline for image preprocessing and feature extraction. Automate steps like resizing (changing dimensions), normalization (scaling pixel values), and feeding images into a model to extract distinguishing features.
- Use a pre-trained Convolutional Neural Network (CNN; type of AI model designed to recognize patterns in images) model to extract features from uploaded images. 
- Use of image embeddings to represent visual data in a lower-dimensional vector space (converting them into simplified numeric representations). This transforms images into compact feature vectors where similar content is geometrically close in the embedding space.
- Search for and return similar images using vector similarity, where two image summaries (vectors) are compared.
- Image classification or captioning to provide semantic descriptions e.g. "cat", "dog", or a short sentence description.

Desirable:
- Integrate an Approximate Nearest Neighbour (ANN) library for scalable image search. Specialized libraries like FAISS (Facebook AI Similarity Search) can perform fast approximate nearest-neighbor searches over large datasets to quickly find the most similar items in huge datasets without checking every single one.
- Implement top-k nearest neighbor search (returning the k most similar results) to return the most visually similar images quickly and efficiently.
- Enable filtering of results by predicted attributes or labels (object categories) such as color, type, or object class.
- Benchmark the system's accuracy and responsiveness using established metrics like precision@k (checks if the top k results are good matches) to evaluate relevance and performance.
- User testing and iterative UI improvements through informal and structured testing.

Optional:
- Support for cloud-based deployment using services like Amazon Web Services
- Integration of OpenAI's CLIP model (advanced model that understands both images and text) to align text and image embeddings for similarity and zero-shot learning (where the model is trained to recognise things without having seen an example of it beforehand).
- Grad-CAM (heatmap) visualizations to explain feature-based retrieval by showing which areas of the image influenced the model decision.
- Mobile compatibility and performance optimization.
- Automatic dataset expansion via web scraping or user-uploaded image augmentation.

## Information about this repository
This is the repository that you are going to use **individually** for developing your project. Please use the resources provided in the module to learn about **plagiarism** and how plagiarism awareness can foster your learning.

Regarding the use of this repository, once a feature (or part of it) is developed and **working** or parts of your system are integrated and **working**, define a commit and push it to the remote repository. You may find yourself making a commit after a productive hour of work (or even after 20 minutes!), for example. Choose commit message wisely and be concise.

Please choose the structure of the contents of this repository that suits the needs of your project but do indicate in this file where the main software artefacts are located.
