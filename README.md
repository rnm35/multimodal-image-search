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
- Implement a backend pipeline for image preprocessing and feature extraction.
- Use a pre-trained CNN model to extract features from uploaded images.
- Use of image embeddings to represent visual data in a lower-dimensional vector space.
- Search for and return similar images using vector similarity.
- Image classification or captioning to provide semantic descriptions.

Desirable:
- Integrate FAISS or an equivalent ANN library for scalable image search.
- Implement top-k nearest neighbor search to return the most visually similar images quickly and efficiently.
- Enable filtering of results by predicted attributes or labels (object categories).
- System evaluation (precision@k, recall, latency).
- User testing and iterative UI improvements.

Optional:
- Support for cloud-based deployment
- Integration of CLIP for multimodal similarity and zero-shot learning.
- Grad-CAM visualizations to explain feature-based retrieval.
- Mobile compatibility and performance optimization.
- Automatic dataset expansion via web scraping or user-uploaded image augmentation.

## Information about this repository
This is the repository that you are going to use **individually** for developing your project. Please use the resources provided in the module to learn about **plagiarism** and how plagiarism awareness can foster your learning.

Regarding the use of this repository, once a feature (or part of it) is developed and **working** or parts of your system are integrated and **working**, define a commit and push it to the remote repository. You may find yourself making a commit after a productive hour of work (or even after 20 minutes!), for example. Choose commit message wisely and be concise.

Please choose the structure of the contents of this repository that suits the needs of your project but do indicate in this file where the main software artefacts are located.
