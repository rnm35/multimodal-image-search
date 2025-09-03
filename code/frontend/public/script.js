//application state
const AppState = {
    currentSection: 'search',
    searchResults: [],
    selectedFile: null,
    uploadQueue: [],
    lastSearchTime: null,
    captionFile: null,
    captionResults: [],
    classifyFile: null,
    classifyResults: [],
    currentSearchTab: 'similarity',
    categoryStats: null,
    explanationsVisible: false,
    lastQueryImage: null,
    explanationResults: [],
    textSearchQuery: '',
    textSearchResults: [],
    clipEmbeddingsReady: false,
    textSearchSuggestions: [],
    colourSearchResults: [],
    colourStatistics: null
};

//DOM elements
const elements = {
    navLinks: document.querySelectorAll('.nav-link'),
    navToggle: document.querySelector('.nav-toggle'),
    navMenu: document.querySelector('.nav-menu'),
    
    //search elements
    searchUploadArea: document.getElementById('searchUploadArea'),
    searchFileInput: document.getElementById('searchFileInput'),
    searchBtn: document.getElementById('searchBtn'),
    topKSelect: document.getElementById('topK'),
    similarityThreshold: document.getElementById('similarityThreshold'),
    rangeValue: document.querySelector('.range-value'),
    
    //upload elements
    uploadArea: document.getElementById('uploadArea'),
    uploadFileInput: document.getElementById('uploadFileInput'),
    uploadQueue: document.getElementById('uploadQueue'),
    queueList: document.getElementById('queueList'),
    startUpload: document.getElementById('startUpload'),
    clearQueue: document.getElementById('clearQueue'),
    
    //results elements
    resultsSection: document.getElementById('results'),
    resultsGrid: document.getElementById('resultsGrid'),
    resultsCount: document.getElementById('resultsCount'),
    searchTime: document.getElementById('searchTime'),
    queryImage: document.getElementById('queryImage'),
    queryImageName: document.getElementById('queryImageName'),
    
    //loading and notifications
    loadingOverlay: document.getElementById('loadingOverlay'),
    loadingText: document.getElementById('loadingText'),
    loadingDetails: document.getElementById('loadingDetails'),
    toastContainer: document.getElementById('toastContainer'),
    
    //search tabs
    searchTabs: document.querySelectorAll('.tab-btn'),
    tabContents: document.querySelectorAll('.tab-content'),
    categorySelect: document.getElementById('categorySelect'),
    categoryLimit: document.getElementById('categoryLimit'),
    categorySearchBtn: document.getElementById('categorySearchBtn'),
    tagsInput: document.getElementById('tagsInput'),
    tagsLimit: document.getElementById('tagsLimit'),
    tagsSearchBtn: document.getElementById('tagsSearchBtn'),
    categoryStatsGrid: document.getElementById('categoryStatsGrid'),
    tagsCloud: document.getElementById('tagsCloud'),
    
    // Text search elements
    textSearchInput: document.getElementById('textSearchInput'),
    textSearchBtn: document.getElementById('textSearchBtn'),
    textSearchSuggestions: document.getElementById('textSearchSuggestions'),
    textTopK: document.getElementById('textTopK'),
    textSimilarityThreshold: document.getElementById('textSimilarityThreshold'),
    textCategoryFilter: document.getElementById('textCategoryFilter'),
    exampleQueries: document.querySelectorAll('.example-query'),
    
    //colour search elements
    colourPicker: document.getElementById('colourPicker'),
    colourHex: document.getElementById('colourHex'),
    colourName: document.getElementById('colourName'),
    colourSearchBtn: document.getElementById('colourSearchBtn'),
    colourSimilarityThreshold: document.getElementById('colourSimilarityThreshold'),
    colourTopK: document.getElementById('colourTopK'),
    colourSwatches: document.querySelectorAll('.colour-swatch'),
    colourStatistics: document.getElementById('colourStatistics'),
    
    //caption elements
    captionUploadArea: document.getElementById('captionUploadArea'),
    captionFileInput: document.getElementById('captionFileInput'),
    captionLimit: document.getElementById('captionLimit'),
    captionPrompt: document.getElementById('captionPrompt'),
    regenerateAll: document.getElementById('regenerateAll'),
    startBatchCaption: document.getElementById('startBatchCaption'),
    singleCaptionPrompt: document.getElementById('singleCaptionPrompt'),
    generateSingleCaption: document.getElementById('generateSingleCaption'),
    captionResults: document.getElementById('captionResults'),
    captionGrid: document.getElementById('captionGrid'),
    captionSummary: document.getElementById('captionSummary'),
    captionProgress: document.getElementById('captionProgress'),
    
    //classification elements
    batchCategorySet: document.getElementById('batchCategorySet'),
    batchClassifyLimit: document.getElementById('batchClassifyLimit'),
    batchGenerateTags: document.getElementById('batchGenerateTags'),
    batchRegenerate: document.getElementById('batchRegenerate'),
    startBatchClassification: document.getElementById('startBatchClassification'),
    classifyUploadArea: document.getElementById('classifyUploadArea'),
    classifyFileInput: document.getElementById('classifyFileInput'),
    classifyControls: document.getElementById('classifyControls'),
    singleCategorySet: document.getElementById('singleCategorySet'),
    singleTopK: document.getElementById('singleTopK'),
    classifySingleImage: document.getElementById('classifySingleImage'),
    classifyStats: document.getElementById('classifyStats'),
    statsGrid: document.getElementById('statsGrid'),
    refreshStats: document.getElementById('refreshStats'),
    classifyResults: document.getElementById('classifyResults'),
    classifyResultsTitle: document.getElementById('classifyResultsTitle'),
    classifyGrid: document.getElementById('classifyGrid'),
    classifyProgress: document.getElementById('classifyProgress'),
    classifyProgressText: document.getElementById('classifyProgressText'),
    classifyProgressFill: document.getElementById('classifyProgressFill'),
    classifyProgressDetails: document.getElementById('classifyProgressDetails'),
    progressText: document.getElementById('progressText'),
    progressFill: document.getElementById('progressFill'),
    progressDetails: document.getElementById('progressDetails'),
    
    //grad-cam explanation elements
    showExplanationsBtn: document.getElementById('showExplanationsBtn'),
    explanationsSection: document.getElementById('explanations'),
    hideExplanationsBtn: document.getElementById('hideExplanationsBtn'),
    generateExplanationsBtn: document.getElementById('generateExplanationsBtn'),
    explanationProgress: document.getElementById('explanationProgress'),
    explanationProgressFill: document.getElementById('explanationProgressFill'),
    explanationProgressText: document.getElementById('explanationProgressText'),
    explanationsGrid: document.getElementById('explanationsGrid')
};

const navigation = {
    init: () => {
        //navigation links
        elements.navLinks.forEach(link => {
            link.addEventListener('click', (e) => {
                e.preventDefault();
                const targetSection = link.getAttribute('href').substring(1);
                navigation.showSection(targetSection);
                navigation.setActiveLink(link);
            });
        });
        
        //mobile navigation toggle optional
        elements.navToggle.addEventListener('click', () => {
            elements.navMenu.classList.toggle('active');
        });
        
        //smooth scroll
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function (e) {
                e.preventDefault();
                const target = document.querySelector(this.getAttribute('href'));
                if (target) {
                    target.scrollIntoView({
                        behavior: 'smooth',
                        block: 'start'
                    });
                }
            });
        });
    },
    
    showSection: (sectionId) => {
        AppState.currentSection = sectionId;
        
        //hide all except hero
        document.querySelectorAll('section:not(#hero)').forEach(section => {
            section.style.display = 'none';
        });
        
        //show target
        const targetSection = document.getElementById(sectionId);
        if (targetSection) {
            targetSection.style.display = 'block';
        }
        
        // special handling for different sections
        switch(sectionId) {
            case 'analytics':
                analytics.updateStats();
                break;
        }
        
        console.log(`Navigated to section: ${sectionId}`);
    },
    
    setActiveLink: (activeLink) => {
        elements.navLinks.forEach(link => link.classList.remove('active'));
        activeLink.classList.add('active');
    }
};

//file upload management
const fileUpload = {
    init: () => {
        //search upload area
        if (elements.searchUploadArea && elements.searchFileInput) {
            fileUpload.setupUploadArea(elements.searchUploadArea, elements.searchFileInput, fileUpload.handleSearchFile);
        }
        
        //bulk upload area
        if (elements.uploadArea && elements.uploadFileInput) {
            fileUpload.setupUploadArea(elements.uploadArea, elements.uploadFileInput, fileUpload.handleUploadFiles);
        }
        
        //upload queue actions
        if (elements.startUpload) {
            elements.startUpload.addEventListener('click', fileUpload.processUploadQueue);
        }
        if (elements.clearQueue) {
            elements.clearQueue.addEventListener('click', fileUpload.clearUploadQueue);
        }
    },
    
    setupUploadArea: (area, input, handler) => {
        //click to upload
        area.addEventListener('click', () => input.click());
        input.addEventListener('change', (e) => handler(e.target.files));
        
        //drag and drop test
        area.addEventListener('dragover', (e) => {
            e.preventDefault();
            area.classList.add('dragover');
        });
        
        area.addEventListener('dragleave', (e) => {
            e.preventDefault();
            area.classList.remove('dragover');
        });
        
        area.addEventListener('drop', (e) => {
            e.preventDefault();
            area.classList.remove('dragover');
            handler(e.dataTransfer.files);
        });
    },
    
    handleSearchFile: (files) => {
        if (files.length === 0) return;
        
        const file = files[0];
        if (!file.type.startsWith('image/')) {
            toast.show('Please select an image file', 'error');
            return;
        }
        
        // store selected file and display preview
        AppState.selectedFile = file;
        
        // display selected file
        const reader = new FileReader();
        reader.onload = (e) => {
            if (elements.queryImage) {
                elements.queryImage.src = e.target.result;
            }
            if (elements.queryImageName) {
                elements.queryImageName.textContent = file.name;
            }
            elements.searchBtn.disabled = false;
            toast.show('Image selected for search', 'success');
            console.log('Search file selected:', file.name);
        };
        reader.readAsDataURL(file);
    },
    
    handleUploadFiles: (files) => {
        Array.from(files).forEach(file => {
            if (file.type.startsWith('image/')) {
                fileUpload.addToQueue(file);
            } else {
                toast.show(`Skipped ${file.name} - not an image`, 'warning');
            }
        });
        
        fileUpload.updateQueueDisplay();
    },
    
    addToQueue: (file) => {
        const queueItem = {
            id: fileUpload.generateId(),
            file: file,
            name: file.name,
            size: file.size,
            status: 'pending',
            preview: null
        };
        
        // generate preview
        const reader = new FileReader();
        reader.onload = (e) => {
            queueItem.preview = e.target.result;
            fileUpload.updateQueueDisplay();
        };
        reader.readAsDataURL(file);
        
        AppState.uploadQueue.push(queueItem);
        toast.show(`Added ${file.name} to upload queue`, 'info');
        console.log(`Added ${file.name} to upload queue`);
    },
    
    updateQueueDisplay: () => {
        if (AppState.uploadQueue.length === 0) {
            if (elements.uploadQueue) {
                elements.uploadQueue.style.display = 'none';
            }
            return;
        }
        
        if (elements.uploadQueue) {
            elements.uploadQueue.style.display = 'block';
        }
        
        if (elements.queueList) {
            elements.queueList.innerHTML = AppState.uploadQueue.map(item => `
                <div class="queue-item" data-id="${item.id}">
                    ${item.preview ? `<img src="${item.preview}" alt="Preview">` : '<div class="preview-placeholder" style="width: 60px; height: 60px; background: var(--bg-tertiary); border-radius: var(--radius-sm);"></div>'}
                    <div class="queue-item-info">
                        <div class="queue-item-name">${item.name}</div>
                        <div class="queue-item-size">${fileUpload.formatFileSize(item.size)}</div>
                    </div>
                    <div class="queue-item-status ${item.status}">${item.status}</div>
                    <button class="btn btn-icon" onclick="fileUpload.removeFromQueue('${item.id}')">
                        <i class="fas fa-times"></i>
                    </button>
                </div>
            `).join('');
        }
    },
    
    removeFromQueue: (id) => {
        AppState.uploadQueue = AppState.uploadQueue.filter(item => item.id !== id);
        fileUpload.updateQueueDisplay();
        console.log('Item removed from queue');
    },
    
    processUploadQueue: async () => {
        if (AppState.uploadQueue.length === 0) return;
        
        console.log('Starting batch upload process...');
        
        loading.show('Uploading images...', 'Processing your images and extracting features');
        
        // disable actions during upload
        if (elements.startUpload) elements.startUpload.disabled = true;
        if (elements.clearQueue) elements.clearQueue.disabled = true;
        
        let successful = 0;
        let failed = 0;
        
        // process each item
        for (let i = 0; i < AppState.uploadQueue.length; i++) {
            const item = AppState.uploadQueue[i];
            item.status = 'uploading';
            fileUpload.updateQueueDisplay();
            
            console.log(`Uploading ${item.name}...`);
            
            try {
                // create formdata for api request
                const formData = new FormData();
                formData.append('image', item.file);
                
                // indicate if this is the last file in batch for auto-rebuilding faiss
                const isLastFile = (i === AppState.uploadQueue.length - 1);
                formData.append('rebuild_index', isLastFile.toString());
                
                // update loading message for last file
                if (isLastFile) {
                    loading.show('Processing final image...', 'Rebuilding search index after upload');
                }
                
                // make api request to backend
                const response = await fetch('http://localhost:5000/api/upload', {
                    method: 'POST',
                    body: formData
                });
                
                if (!response.ok) {
                    throw new Error(`Upload failed: ${response.status} ${response.statusText}`);
                }
                
                const result = await response.json();
                console.log(`Upload successful for ${item.name}:`, result);
                
                // special feedback for index rebuild
                if (result.index_rebuilt) {
                    console.log('FAISS index rebuilt - new images are now searchable!');
                } else if (isLastFile && 'index_rebuilt' in result) {
                    console.log(' FAISS index rebuild failed - new images may not appear in search');
                }
                
                // display auto-generated caption if available
                if (result.auto_caption) {
                    console.log(`Auto-generated caption for ${item.name}: "${result.auto_caption}"`);
                    item.caption = result.auto_caption;
                    item.caption_confidence = result.caption_confidence;
                }
                
                item.status = 'completed';
                successful++;
                
            } catch (error) {
                console.error(`Upload failed for ${item.name}:`, error);
                item.status = 'error';
                failed++;
            }
            
            fileUpload.updateQueueDisplay();
        }
        
        loading.hide();
        
        // show results with index rebuild status
        let message = '';
        let indexRebuilt = false;
        
        // sheck if index was rebuilt (from last successful upload)
        if (successful > 0) {
            //  track by checking if the last successful item had index rebuild
            indexRebuilt = true;
        }
        
        if (successful > 0 && failed === 0) {
            message = `Successfully uploaded ${successful} images`;
            if (indexRebuilt) {
                message += ' - Auto-synced and searchable!';
            }
            toast.show(message, 'success');
        } else if (successful > 0 && failed > 0) {
            message = `Uploaded ${successful} images, ${failed} failed`;
            if (indexRebuilt) {
                message += ' - Successful uploads auto-synced and searchable!';
            }
            toast.show(message, 'warning');
        } else {
            toast.show(`Upload failed for all ${failed} images`, 'error');
        }
        
        console.log(`Upload completed: ${successful} successful, ${failed} failed`);
        
        // re-enable actions
        if (elements.startUpload) elements.startUpload.disabled = false;
        if (elements.clearQueue) elements.clearQueue.disabled = false;
        
        // clear queue after upload (only successful ones, or all after delay)
        setTimeout(() => {
            fileUpload.clearUploadQueue();
        }, 3000);
    },
    
    clearUploadQueue: () => {
        AppState.uploadQueue = [];
        fileUpload.updateQueueDisplay();
        console.log('Upload queue cleared');
    },
    
    generateId: () => {
        return Math.random().toString(36).substr(2, 9);
    },
    
    formatFileSize: (bytes) => {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }
};

//search management
const search = {
    init: () => {
        if (elements.searchBtn) {
            elements.searchBtn.addEventListener('click', search.performSearch);
        }
        if (elements.similarityThreshold && elements.rangeValue) {
            elements.similarityThreshold.addEventListener('input', search.updateThresholdDisplay);
        }
    },
    
    updateThresholdDisplay: () => {
        if (elements.rangeValue && elements.similarityThreshold) {
            elements.rangeValue.textContent = elements.similarityThreshold.value;
        }
    },
    
    performSearch: async () => {
        if (!AppState.selectedFile) {
            toast.show('Please select an image first', 'error');
            return;
        }
        
        const topK = parseInt(elements.topKSelect?.value || 5);
        const threshold = parseFloat(elements.similarityThreshold?.value || 0.01);
        
        console.log('Starting search...', { topK, threshold, file: AppState.selectedFile.name });
        
        loading.show('Searching for similar images...', 'Extracting features and comparing with database');
        
        const startTime = performance.now();
        
        try {
            //create formdata for api request
            const formData = new FormData();
            formData.append('image', AppState.selectedFile);
            formData.append('top_k', topK);
            
            // make api request to backend
            const response = await fetch('http://localhost:5000/api/search', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`Search failed: ${response.status} ${response.statusText}`);
            }
            
            const result = await response.json();
            const endTime = performance.now();
            const searchTime = Math.round(endTime - startTime);
            
            console.log('Search API response:', result);
            console.log(`Search completed in ${searchTime}ms`);
            
            // transform api response to frontend format
            const searchResults = result.similar_images.map((img, index) => {
                // extrract processed filename from filepath
                const processedFilename = img.filepath ? img.filepath.split(/[/\\]/).pop() : null;
                const imageUrl = processedFilename 
                    ? `http://localhost:5000/static/processed/${processedFilename}`
                    : `http://localhost:5000/static/processed/${img.filename.replace(/\.(jpg|jpeg|png)$/i, '_resized.jpg')}`;
                
                console.log(`[DEBUG] Image ${index}: filename=${img.filename}, filepath=${img.filepath}, processedFilename=${processedFilename}, imageUrl=${imageUrl}`);
                
                return {
                    id: img.id,
                    filename: img.filename,
                    similarity: img.similarity_score, // backend returns similarity_score
                    rank: img.rank || (index + 1), // use backend rank or fallback to index
                    path: imageUrl,
                    auto_caption: img.auto_caption || "",
                    manual_caption: img.manual_caption || "",
                    display_caption: img.display_caption || "",
                    caption_confidence: img.caption_confidence
                };
            });
            
            AppState.searchResults = searchResults;
            AppState.lastSearchTime = searchTime; // store for display
            
            search.displayResults(searchResults);
            navigation.showSection('results');
            
            loading.hide();
            toast.show(`Found ${searchResults.length} similar images`, 'success');
            
            console.log(`Search completed: Found ${searchResults.length} results`);
            
        } catch (error) {
            console.error('Search error:', error);
            loading.hide();
            toast.show(`Search failed: ${error.message}`, 'error');
        }
    },

    displayResults: (results) => {
        if (!elements.resultsCount || !elements.searchTime || !elements.resultsGrid) {
            return;
        }
        
        elements.resultsCount.textContent = `${results.length} results`;
        elements.searchTime.textContent = `in ${AppState.lastSearchTime || 'unknown'}ms`;
        
        elements.resultsGrid.innerHTML = results.map(result => `
            <div class="result-card">
                <img src="${result.path}" 
                     alt="${result.display_caption || result.filename}" 
                     class="result-image"
                     onerror="this.style.display='none'; this.nextElementSibling.style.display='flex';">
                <div class="image-error" style="display:none; align-items:center; justify-content:center; height:150px; background:#f0f0f0; colour:#666;">
                    <i class="fas fa-image"></i> Image not found
                </div>
                <div class="result-info">
                    <div class="result-filename">${result.filename}</div>
                    ${result.display_caption ? `
                        <div class="result-caption">
                            <i class="fas fa-comment"></i>
                            <span>${result.display_caption}</span>
                            ${result.caption_confidence ? `
                                <span class="caption-confidence">(${(result.caption_confidence * 100).toFixed(0)}%)</span>
                            ` : ''}
                        </div>
                    ` : ''}
                    ${result.primary_category ? `
                        <div class="result-category">
                            <i class="fas fa-tag"></i>
                            <span class="category-label">${result.primary_category}</span>
                            ${result.classification_confidence ? `
                                <span class="classification-confidence">(${(result.classification_confidence * 100).toFixed(0)}%)</span>
                            ` : ''}
                        </div>
                    ` : ''}
                    ${result.tags && result.tags.length > 0 ? `
                        <div class="result-tags">
                            <i class="fas fa-hashtag"></i>
                            <div class="tags-list">
                                ${result.tags.slice(0, 3).map(tag => `<span class="tag-chip small">${tag}</span>`).join('')}
                                ${result.tags.length > 3 ? `<span class="tag-more">+${result.tags.length - 3} more</span>` : ''}
                            </div>
                        </div>
                    ` : ''}
                    <div class="result-similarity">
                        <span>Rank #${result.rank}</span>
                        <span class="similarity-score">${result.similarity ? (result.similarity * 100).toFixed(1) + '%' : 'N/A'}</span>
                    </div>
                </div>
            </div>
        `).join('');
        
        if (elements.resultsSection) {
            elements.resultsSection.style.display = 'block';
        }
        
        // Update explanations module with query image and results
        if (AppState.selectedFile) {
            const queryImageFileName = AppState.selectedFile.name.replace(/\.(jpg|jpeg|png)$/i, '_resized.jpg');
            explanations.updateSearchResults(queryImageFileName, results);
        }
    }
};

// toast notification system
const toast = {
    show: (message, type = 'info', duration = 3000) => {
        const toastEl = document.createElement('div');
        toastEl.className = `toast ${type}`;
        toastEl.innerHTML = `
            <i class="fas fa-${toast.getIcon(type)}"></i>
            <span>${message}</span>
        `;
        
        if (elements.toastContainer) {
            elements.toastContainer.appendChild(toastEl);
        }
        
        setTimeout(() => {
            toastEl.style.animation = 'slideOut 0.3s ease-in forwards';
            setTimeout(() => toastEl.remove(), 300);
        }, duration);
    },
    
    getIcon: (type) => {
        const icons = {
            success: 'check-circle',
            error: 'exclamation-circle',
            info: 'info-circle',
            warning: 'exclamation-triangle'
        };
        return icons[type] || 'info-circle';
    }
};

// loading management
const loading = {
    show: (text = 'Processing...', details = 'Please wait while we process your request') => {
        if (elements.loadingText) elements.loadingText.textContent = text;
        if (elements.loadingDetails) elements.loadingDetails.textContent = details;
        if (elements.loadingOverlay) elements.loadingOverlay.style.display = 'flex';
    },
    
    hide: () => {
        if (elements.loadingOverlay) elements.loadingOverlay.style.display = 'none';
    }
};

// analytics management
const analytics = {
    init: () => {
        // update stats periodically
        setInterval(() => {
            if (AppState.currentSection === 'analytics') {
                analytics.updateStats();
            }
        }, 5000);
    },
    
    updateStats: () => {
        // simulate real-time data updates
        const stats = {
            totalImages: 51 + Math.floor(Math.random() * 10),
            storageUsed: `${(125 + Math.random() * 50).toFixed(1)} MB`,
            indexSize: `${(2.5 + Math.random() * 1).toFixed(1)} MB`,
            avgSearchTime: `${(245 + Math.floor(Math.random() * 100))} ms`,
            cacheHitRate: `${(87 + Math.floor(Math.random() * 10))}%`,
            memoryUsage: `${(156 + Math.floor(Math.random() * 50))} MB`
        };
        
        Object.entries(stats).forEach(([key, value]) => {
            const element = document.getElementById(key);
            if (element) {
                element.textContent = value;
            }
        });
        
        // update recent activity
        analytics.updateRecentActivity();
    },
    
    updateRecentActivity: () => {
        const activities = [
            { time: `${Math.floor(Math.random() * 10) + 1} min ago`, desc: `Search completed (${Math.floor(Math.random() * 8) + 1} results)` },
            { time: `${Math.floor(Math.random() * 30) + 10} min ago`, desc: `Image uploaded: nature_${String(Math.floor(Math.random() * 100)).padStart(3, '0')}.jpg` },
            { time: `${Math.floor(Math.random() * 3) + 1} hour ago`, desc: `Index rebuilt (${51 + Math.floor(Math.random() * 10)} images)` }
        ];
        
        const activityContainer = document.getElementById('recentActivity');
        if (activityContainer) {
            activityContainer.innerHTML = activities.map(activity => `
                <div class="activity-item">
                    <span class="activity-time">${activity.time}</span>
                    <span class="activity-desc">${activity.desc}</span>
                </div>
            `).join('');
        }
    }
};

//caption management
const captions = {
    init: () => {
        if (elements.startBatchCaption) {
            elements.startBatchCaption.addEventListener('click', captions.startBatchGeneration);
        }
        if (elements.generateSingleCaption) {
            elements.generateSingleCaption.addEventListener('click', captions.generateSingleCaption);
        }
        
        // file upload for single caption
        if (elements.captionUploadArea && elements.captionFileInput) {
            captions.setupCaptionUpload();
        }
    },
    
    setupCaptionUpload: () => {
        elements.captionUploadArea.addEventListener('click', () => {
            elements.captionFileInput.click();
        });
        
        elements.captionFileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                AppState.captionFile = file;
                elements.generateSingleCaption.disabled = false;
                elements.captionUploadArea.classList.add('has-file');
                elements.captionUploadArea.querySelector('h4').textContent = file.name;
                console.log('Caption file selected:', file.name);
            }
        });
        
        // drag and drop for caption upload
        elements.captionUploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            elements.captionUploadArea.classList.add('drag-over');
        });
        
        elements.captionUploadArea.addEventListener('dragleave', () => {
            elements.captionUploadArea.classList.remove('drag-over');
        });
        
        elements.captionUploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            elements.captionUploadArea.classList.remove('drag-over');
            
            const file = e.dataTransfer.files[0];
            if (file && file.type.startsWith('image/')) {
                AppState.captionFile = file;
                elements.generateSingleCaption.disabled = false;
                elements.captionUploadArea.classList.add('has-file');
                elements.captionUploadArea.querySelector('h4').textContent = file.name;
                console.log('Caption file dropped:', file.name);
            }
        });
    },
    
    startBatchGeneration: async () => {
        const limit = parseInt(elements.captionLimit?.value || 10);
        const prompt = elements.captionPrompt?.value?.trim() || null;
        const regenerate = elements.regenerateAll?.checked || false;
        
        console.log('Starting batch caption generation...', { limit, prompt, regenerate });
        
        loading.show('Starting batch caption generation...', 'Analyzing images and generating captions');
        captions.showProgress(true);
        
        try {
            const formData = new FormData();
            formData.append('limit', limit);
            formData.append('regenerate', regenerate);
            if (prompt) formData.append('prompt', prompt);
            
            const response = await fetch('http://localhost:5000/api/caption/batch', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`Batch caption generation failed: ${response.status} ${response.statusText}`);
            }
            
            const result = await response.json();
            console.log('Batch caption result:', result);
            
            AppState.captionResults = result.results || [];
            captions.displayBatchResults(result);
            
            loading.hide();
            captions.showProgress(false);
            
            if (result.successful > 0) {
                toast.show(`Successfully generated ${result.successful} captions!`, 'success');
            } else {
                toast.show('No captions were generated. Check if images need captioning.', 'warning');
            }
            
        } catch (error) {
            console.error('Batch caption generation error:', error);
            loading.hide();
            captions.showProgress(false);
            toast.show(`Batch caption generation failed: ${error.message}`, 'error');
        }
    },
    
    generateSingleCaption: async () => {
        if (!AppState.captionFile) {
            toast.show('Please select an image first', 'error');
            return;
        }
        
        const prompt = elements.singleCaptionPrompt?.value?.trim() || null;
        
        console.log('Generating single caption...', { file: AppState.captionFile.name, prompt });
        
        loading.show('Generating caption...', 'Processing image with BLIP AI model');
        
        try {
            const formData = new FormData();
            formData.append('image', AppState.captionFile);
            if (prompt) formData.append('prompt', prompt);
            
            const response = await fetch('http://localhost:5000/api/caption', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`Caption generation failed: ${response.status} ${response.statusText}`);
            }
            
            const result = await response.json();
            console.log('Single caption result:', result);
            
            loading.hide();
            
            // display single result
            captions.displaySingleResult(result);
            toast.show('Caption generated successfully!', 'success');
            
        } catch (error) {
            console.error('Single caption generation error:', error);
            loading.hide();
            toast.show(`Caption generation failed: ${error.message}`, 'error');
        }
    },
    
    displayBatchResults: (result) => {
        if (!elements.captionResults || !elements.captionGrid || !elements.captionSummary) return;
        
        elements.captionSummary.innerHTML = `
            <div class="summary-stats">
                <span class="stat success">${result.successful} successful</span>
                <span class="stat error">${result.failed} failed</span>
                <span class="stat total">${result.processed} total processed</span>
            </div>
        `;
        
        elements.captionGrid.innerHTML = result.results.map(item => `
            <div class="caption-result-card ${item.status}">
                <div class="result-header">
                    <span class="filename">${item.filename}</span>
                    <span class="status-indicator">
                        <i class="fas fa-${item.status === 'success' ? 'check-circle' : 'exclamation-circle'}"></i>
                    </span>
                </div>
                <div class="caption-content">
                    ${item.status === 'success' ? `
                        <div class="caption-text">
                            <i class="fas fa-comment"></i>
                            <span>"${item.caption}"</span>
                        </div>
                    ` : `
                        <div class="error-text">
                            <i class="fas fa-exclamation-triangle"></i>
                            <span>${item.error || 'Caption generation failed'}</span>
                        </div>
                    `}
                </div>
            </div>
        `).join('');
        
        elements.captionResults.style.display = 'block';
        elements.captionResults.scrollIntoView({ behavior: 'smooth' });
    },
    
    displaySingleResult: (result) => {
        if (!elements.captionResults || !elements.captionGrid || !elements.captionSummary) return;
        
        elements.captionSummary.innerHTML = `
            <div class="summary-stats">
                <span class="stat success">Single caption generated</span>
                ${result.prompt ? `<span class="stat info">With prompt: "${result.prompt}"</span>` : ''}
            </div>
        `;
        
        elements.captionGrid.innerHTML = `
            <div class="caption-result-card success single-result">
                <div class="result-header">
                    <span class="filename">${AppState.captionFile.name}</span>
                    <span class="status-indicator">
                        <i class="fas fa-check-circle"></i>
                    </span>
                </div>
                <div class="caption-content">
                    <div class="caption-text">
                        <i class="fas fa-comment"></i>
                        <span>"${result.caption}"</span>
                    </div>
                    ${result.prompt ? `
                        <div class="prompt-used">
                            <i class="fas fa-tag"></i>
                            <span>Prompt: "${result.prompt}"</span>
                        </div>
                    ` : ''}
                </div>
            </div>
        `;
        
        elements.captionResults.style.display = 'block';
        elements.captionResults.scrollIntoView({ behavior: 'smooth' });
    },
    
    showProgress: (show) => {
        if (!elements.captionProgress) return;
        
        elements.captionProgress.style.display = show ? 'block' : 'none';
        
        if (show) {
            // simulate progress for batch operations
            let progress = 0;
            const limit = parseInt(elements.captionLimit?.value || 10);
            
            elements.progressText.textContent = `0 / ${limit} completed`;
            elements.progressFill.style.width = '0%';
            elements.progressDetails.textContent = 'Initializing BLIP model...';
            
            const progressInterval = setInterval(() => {
                progress += Math.random() * 10;
                if (progress > 90) progress = 90; // cap at 90% until actual completion
                
                const completed = Math.floor((progress / 100) * limit);
                elements.progressText.textContent = `${completed} / ${limit} completed`;
                elements.progressFill.style.width = `${progress}%`;
                elements.progressDetails.textContent = `Processing image ${completed + 1} of ${limit}...`;
            }, 1000);
            
            // store interval for cleanup
            AppState.progressInterval = progressInterval;
        } else {
            // complete progress and cleanup
            if (AppState.progressInterval) {
                clearInterval(AppState.progressInterval);
                AppState.progressInterval = null;
            }
            
            setTimeout(() => {
                elements.progressFill.style.width = '100%';
                elements.progressDetails.textContent = 'Caption generation completed!';
            }, 100);
        }
    }
};

//search tabs functionality
const searchTabs = {
    init: () => {
        //tab switching
        elements.searchTabs.forEach(tab => {
            tab.addEventListener('click', (e) => {
                const targetTab = e.currentTarget.dataset.tab;
                searchTabs.switchTab(targetTab);
            });
        });
        
        //category search
        if (elements.categorySearchBtn) {
            elements.categorySearchBtn.addEventListener('click', searchTabs.searchByCategory);
        }
        
        //tags search
        if (elements.tagsSearchBtn) {
            elements.tagsSearchBtn.addEventListener('click', searchTabs.searchByTags);
        }
        
        //tag chip clicks
        if (elements.tagsCloud) {
            elements.tagsCloud.addEventListener('click', (e) => {
                if (e.target.classList.contains('tag-chip')) {
                    const tag = e.target.dataset.tag;
                    searchTabs.addTagToInput(tag);
                }
            });
        }
        
        //category stat clicks
        if (elements.categoryStatsGrid) {
            elements.categoryStatsGrid.addEventListener('click', (e) => {
                if (e.target.closest('.category-stat')) {
                    const category = e.target.closest('.category-stat').dataset.category;
                    if (category && elements.categorySelect) {
                        elements.categorySelect.value = category;
                        searchTabs.searchByCategory();
                    }
                }
            });
        }
        
        //load initial category data
        searchTabs.loadCategories();
        
        //input validation
        if (elements.tagsInput) {
            elements.tagsInput.addEventListener('input', () => {
                const hasInput = elements.tagsInput.value.trim().length > 0;
                elements.tagsSearchBtn.disabled = !hasInput;
            });
        }
        
        if (elements.categorySelect) {
            elements.categorySelect.addEventListener('change', () => {
                const hasSelection = elements.categorySelect.value !== '';
                elements.categorySearchBtn.disabled = !hasSelection;
            });
        }
    },
    
    switchTab: (tabName) => {
        //update state
        AppState.currentSearchTab = tabName;
        
        //update tab buttons
        elements.searchTabs.forEach(tab => {
            tab.classList.toggle('active', tab.dataset.tab === tabName);
        });
        
        //update tab content
        elements.tabContents.forEach(content => {
            content.classList.toggle('active', content.id === `${tabName}Tab`);
        });
    },
    
    loadCategories: async () => {
        try {
            const response = await fetch('/api/categories');
            const data = await response.json();
            
            if (data.available_categories && data.available_categories.categories) {
                searchTabs.populateCategorySelect(data.available_categories.categories.general);
            }
            
            if (data.database_stats) {
                AppState.categoryStats = data.database_stats;
                searchTabs.displayCategoryStats(data.database_stats);
            }
        } catch (error) {
            console.warn('Failed to load categories:', error);
            //fallback categories
            const fallbackCategories = ['person', 'animal', 'vehicle', 'nature', 'food', 'building', 'object', 'art', 'sports', 'technology'];
            searchTabs.populateCategorySelect(fallbackCategories);
        }
    },
    
    populateCategorySelect: (categories) => {
        if (!elements.categorySelect) return;
        
        elements.categorySelect.innerHTML = '<option value="">Select a category...</option>';
        categories.forEach(category => {
            const option = document.createElement('option');
            option.value = category.replace('a photo of ', '').replace('a photo of a ', '');
            option.textContent = option.value.charAt(0).toUpperCase() + option.value.slice(1);
            elements.categorySelect.appendChild(option);
        });
    },
    
    displayCategoryStats: (stats) => {
        if (!elements.categoryStatsGrid) return;
        
        const categories = stats.categories || {};
        const totalImages = stats.total_images || 0;
        
        if (Object.keys(categories).length === 0) {
            elements.categoryStatsGrid.innerHTML = '<p>No categorized images found. Upload and classify some images first!</p>';
            return;
        }
        
        const statsHtml = Object.entries(categories)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 8)
            .map(([category, count]) => `
                <div class="category-stat" data-category="${category}">
                    <span class="stat-number">${count}</span>
                    <span class="stat-label">${category}</span>
                </div>
            `).join('');
        
        elements.categoryStatsGrid.innerHTML = statsHtml;
    },
    
    searchByCategory: async () => {
        const category = elements.categorySelect.value;
        const limit = elements.categoryLimit.value || 20;
        
        if (!category) {
            toast.show('Please select a category', 'warning');
            return;
        }
        
        try {
            loading.show('Searching images by category...', `Finding ${category} images`);
            
            const response = await fetch(`http://localhost:5000/api/search/category?category=${encodeURIComponent(category)}&limit=${limit}`);
            const data = await response.json();
            
            if (response.ok) {
                AppState.searchResults = data.results.map((result, index) => ({
                    filename: result.filename,
                    path: result.image_url,
                    similarity: null,
                    rank: index + 1,
                    display_caption: result.caption,
                    primary_category: result.primary_category,
                    classification_confidence: result.classification_confidence
                }));
                
                search.displayResults();
                navigation.showSection('results');
                
                //update results header
                elements.resultsCount.textContent = data.results.length;
                elements.searchTime.textContent = 'Instant';
                
                toast.show(`Found ${data.results.length} images in category "${category}"`, 'success');
            } else {
                throw new Error(data.error || 'Category search failed');
            }
        } catch (error) {
            console.error('Category search error:', error);
            toast.show(`Category search failed: ${error.message}`, 'error');
        } finally {
            loading.hide();
        }
    },
    
    searchByTags: async () => {
        const tags = elements.tagsInput.value.trim();
        const limit = elements.tagsLimit.value || 20;
        
        if (!tags) {
            toast.show('Please enter some tags', 'warning');
            return;
        }
        
        try {
            loading.show('Searching images by tags...', `Finding images with: ${tags}`);
            
            const response = await fetch(`http://localhost:5000/api/search/tags?tags=${encodeURIComponent(tags)}&limit=${limit}`);
            const data = await response.json();
            
            if (response.ok) {
                AppState.searchResults = data.results.map((result, index) => ({
                    filename: result.filename,
                    path: result.image_url,
                    similarity: null,
                    rank: index + 1,
                    display_caption: result.caption,
                    primary_category: result.primary_category,
                    tags: result.tags
                }));
                
                search.displayResults();
                navigation.showSection('results');
                
                //update results header
                elements.resultsCount.textContent = data.results.length;
                elements.searchTime.textContent = 'Instant';
                
                toast.show(`Found ${data.results.length} images with tags: ${tags}`, 'success');
            } else {
                throw new Error(data.error || 'Tag search failed');
            }
        } catch (error) {
            console.error('Tag search error:', error);
            toast.show(`Tag search failed: ${error.message}`, 'error');
        } finally {
            loading.hide();
        }
    },
    
    addTagToInput: (tag) => {
        if (!elements.tagsInput) return;
        
        const currentTags = elements.tagsInput.value.trim();
        const tags = currentTags ? currentTags.split(',').map(t => t.trim()) : [];
        
        if (!tags.includes(tag)) {
            tags.push(tag);
            elements.tagsInput.value = tags.join(', ');
            elements.tagsSearchBtn.disabled = false;
        }
    }
};

//classification functionality
const classification = {
    init: () => {
        //batch classification
        if (elements.startBatchClassification) {
            elements.startBatchClassification.addEventListener('click', classification.startBatchClassification);
        }
        
        //single image classification upload
        if (elements.classifyUploadArea && elements.classifyFileInput) {
            fileUpload.setupUploadArea(elements.classifyUploadArea, elements.classifyFileInput, classification.handleClassifyFile);
        }
        
        //single image classification
        if (elements.classifySingleImage) {
            elements.classifySingleImage.addEventListener('click', classification.classifySingleImage);
        }
        
        //refresh stats
        if (elements.refreshStats) {
            elements.refreshStats.addEventListener('click', classification.loadStats);
        }
        
        //load initial stats
        classification.loadStats();
    },
    
    handleClassifyFile: (file) => {
        AppState.classifyFile = file;
        if (elements.classifyControls) {
            elements.classifyControls.style.display = 'block';
        }
        toast.show('Image selected for classification', 'info');
    },
    
    startBatchClassification: async () => {
        const categorySet = elements.batchCategorySet.value || 'general';
        const limit = elements.batchClassifyLimit.value || 10;
        const generateTags = elements.batchGenerateTags.checked;
        const regenerate = elements.batchRegenerate.checked;
        
        try {
            classification.showProgress(true);
            classification.updateProgress(0, 'Starting batch classification...');
            
            const formData = new FormData();
            formData.append('category_set', categorySet);
            formData.append('limit', limit);
            formData.append('generate_tags', generateTags);
            formData.append('regenerate', regenerate);
            
            const response = await fetch('/api/classify/batch', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (response.ok) {
                classification.updateProgress(100, `Completed: ${data.successful} successful, ${data.failed} failed`);
                AppState.classifyResults = data.results;
                classification.displayResults(data);
                classification.loadStats(); //refresh stats
                
                toast.show(`Batch classification completed: ${data.successful}/${data.processed} successful`, 'success');
            } else {
                throw new Error(data.error || 'Batch classification failed');
            }
        } catch (error) {
            console.error('Batch classification error:', error);
            classification.updateProgress(0, 'Classification failed');
            toast.show(`Batch classification failed: ${error.message}`, 'error');
        } finally {
            setTimeout(() => classification.showProgress(false), 2000);
        }
    },
    
    classifySingleImage: async () => {
        if (!AppState.classifyFile) {
            toast.show('Please select an image first', 'warning');
            return;
        }
        
        const categorySet = elements.singleCategorySet.value || 'general';
        const topK = elements.singleTopK.value || 3;
        
        try {
            loading.show('Classifying image...', 'Analyzing image content with CLIP');
            
            const formData = new FormData();
            formData.append('image', AppState.classifyFile);
            formData.append('category_set', categorySet);
            formData.append('top_k', topK);
            formData.append('generate_tags', 'true');
            
            const response = await fetch('/api/classify', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (response.ok) {
                const result = {
                    filename: AppState.classifyFile.name,
                    primary_category: data.primary_category,
                    confidence: data.confidence_score,
                    classifications: data.classifications,
                    tags: data.tags,
                    status: 'success'
                };
                
                AppState.classifyResults = [result];
                classification.displayResults({ results: [result], processed: 1 });
                
                toast.show(`Image classified as: ${data.primary_category}`, 'success');
            } else {
                throw new Error(data.error || 'Classification failed');
            }
        } catch (error) {
            console.error('Single classification error:', error);
            toast.show(`Classification failed: ${error.message}`, 'error');
        } finally {
            loading.hide();
        }
    },
    
    loadStats: async () => {
        try {
            const response = await fetch('/api/categories');
            const data = await response.json();
            
            if (response.ok && data.database_stats) {
                classification.displayStats(data.database_stats);
                elements.classifyStats.style.display = 'block';
            }
        } catch (error) {
            console.warn('Failed to load classification stats:', error);
        }
    },
    
    displayStats: (stats) => {
        if (!elements.statsGrid) return;
        
        const statsHtml = `
            <div class="stat-card">
                <h4>Total Images</h4>
                <span class="stat-number">${stats.total_images}</span>
            </div>
            <div class="stat-card">
                <h4>Classified</h4>
                <span class="stat-number">${stats.classified_images}</span>
            </div>
            <div class="stat-card">
                <h4>Classification Rate</h4>
                <span class="stat-number">${(stats.classification_rate * 100).toFixed(1)}%</span>
            </div>
            <div class="stat-card">
                <h4>Categories</h4>
                <span class="stat-number">${Object.keys(stats.categories).length}</span>
            </div>
        `;
        
        elements.statsGrid.innerHTML = statsHtml;
    },
    
    displayResults: (data) => {
        if (!elements.classifyResults || !elements.classifyGrid) return;
        
        elements.classifyResultsTitle.textContent = `Classification Results (${data.results?.length || 0})`;
        
        const resultsHtml = data.results.map(result => `
            <div class="classify-result-card">
                <div class="classify-result-info">
                    <div class="classify-result-filename">${result.filename}</div>
                    <div class="classify-result-category">
                        <span class="category-label">${result.primary_category}</span>
                        <span class="confidence">${(result.confidence * 100).toFixed(1)}% confidence</span>
                    </div>
                    ${result.tags && result.tags.length > 0 ? `
                        <div class="classify-result-tags">
                            ${result.tags.slice(0, 5).map(tag => `<span class="tag">${tag.tag || tag}</span>`).join('')}
                        </div>
                    ` : ''}
                </div>
            </div>
        `).join('');
        
        elements.classifyGrid.innerHTML = resultsHtml;
        elements.classifyResults.style.display = 'block';
    },
    
    showProgress: (show) => {
        if (elements.classifyProgress) {
            elements.classifyProgress.style.display = show ? 'block' : 'none';
        }
    },
    
    updateProgress: (percentage, message) => {
        if (elements.classifyProgressFill) {
            elements.classifyProgressFill.style.width = `${percentage}%`;
        }
        if (elements.classifyProgressText) {
            elements.classifyProgressText.textContent = `${percentage}% complete`;
        }
        if (elements.classifyProgressDetails) {
            elements.classifyProgressDetails.textContent = message;
        }
    }
};

//grad-cam explanations
const explanations = {
    init: () => {
        //bind event handlers
        if (elements.showExplanationsBtn) {
            elements.showExplanationsBtn.addEventListener('click', explanations.showExplanations);
        }
        
        if (elements.hideExplanationsBtn) {
            elements.hideExplanationsBtn.addEventListener('click', explanations.hideExplanations);
        }
        
        if (elements.generateExplanationsBtn) {
            elements.generateExplanationsBtn.addEventListener('click', explanations.generateSearchExplanations);
        }
    },
    
    showExplanations: () => {
        if (elements.explanationsSection) {
            elements.explanationsSection.style.display = 'block';
            AppState.explanationsVisible = true;
            
            //scroll to explanations section
            elements.explanationsSection.scrollIntoView({ 
                behavior: 'smooth', 
                block: 'start' 
            });
        }
    },
    
    hideExplanations: () => {
        if (elements.explanationsSection) {
            elements.explanationsSection.style.display = 'none';
            AppState.explanationsVisible = false;
        }
    },
    
    generateSearchExplanations: async () => {
        if (!AppState.lastQueryImage || !AppState.searchResults || AppState.searchResults.length === 0) {
            utils.showToast('No search results to explain. Please perform a search first.', 'warning');
            return;
        }
        
        try {
            explanations.showProgress(true, 'Generating visual explanations...');
            
            //prepare request data
            const queryImagePath = AppState.lastQueryImage;
            const similarImages = AppState.searchResults.slice(0, 5).map(result => result.filename);
            
            const requestBody = {
                query_image: queryImagePath,
                similar_images: similarImages,
                max_explanations: 5
            };
            
            console.log('[DEBUG] Generating explanations for:', requestBody);
            
            // call api
            const response = await fetch('http://localhost:5000/api/gradcam/explain-search', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestBody)
            });
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            const data = await response.json();
            console.log('[DEBUG] Explanation API response:', data);
            
            // store results
            AppState.explanationResults = data;
            
            // display explanations
            explanations.displayExplanations(data);
            explanations.showProgress(false);
            
            utils.showToast('Visual explanations generated successfully!', 'success');
            
        } catch (error) {
            console.error('[ERROR] Failed to generate explanations:', error);
            explanations.showProgress(false);
            utils.showToast(`Failed to generate explanations: ${error.message}`, 'error');
        }
    },
    
    displayExplanations: (data) => {
        if (!elements.explanationsGrid || !data.explanation_urls) return;
        
        const explanationCards = [];
        
        //query image explanation
        if (data.explanation_urls.query) {
            explanationCards.push(explanations.createExplanationCard(
                'Query Image',
                'query',
                data.query_image,
                data.explanation_urls.query,
                'This heatmap shows which areas of your query image were most important for feature extraction.'
            ));
        }
        
        // Similar images explanations
        Object.keys(data.explanation_urls).forEach(key => {
            if (key.startsWith('similar_')) {
                const index = parseInt(key.split('_')[1]);
                const similarResult = AppState.searchResults[index - 1];
                
                if (similarResult) {
                    explanationCards.push(explanations.createExplanationCard(
                        `Similar Image #${index}`,
                        'similar',
                        similarResult.filename,
                        data.explanation_urls[key],
                        `This heatmap shows which areas contributed to the similarity with your query image.`,
                        similarResult.similarity
                    ));
                }
            }
        });
        
        elements.explanationsGrid.innerHTML = explanationCards.join('');
        
        //bind click events for overlay viewing
        explanations.bindOverlayEvents();
    },
    
    createExplanationCard: (title, type, originalImage, gradcamUrl, description, similarity = null) => {
        const originalImageUrl = originalImage.includes('_resized') 
            ? `http://localhost:5000/static/processed/${originalImage}`
            : `http://localhost:5000/static/processed/${originalImage.replace(/\.(jpg|jpeg|png)$/i, '_resized.jpg')}`;
            
        const similarityText = similarity ? `${(similarity * 100).toFixed(1)}% similar` : '';
        
        return `
            <div class="explanation-card">
                <div class="explanation-header">
                    <h3 class="explanation-title">
                        ${title}
                        <span class="explanation-type ${type}">${type}</span>
                    </h3>
                </div>
                
                <div class="explanation-images">
                    <div class="explanation-image">
                        <img src="${originalImageUrl}" alt="Original image" />
                        <div class="image-label">Original</div>
                    </div>
                    <div class="explanation-image">
                        <img src="${gradcamUrl}" alt="Grad-CAM overlay" />
                        <div class="image-label">Grad-CAM Heatmap</div>
                    </div>
                </div>
                
                <div class="explanation-details">
                    ${similarity ? `
                        <div class="explanation-stats">
                            <div class="explanation-stat">
                                <span class="stat-value">${(similarity * 100).toFixed(1)}%</span>
                                <span class="stat-label">Similarity</span>
                            </div>
                            <div class="explanation-stat">
                                <span class="stat-value">#${AppState.searchResults.findIndex(r => r.filename === originalImage) + 1}</span>
                                <span class="stat-label">Rank</span>
                            </div>
                        </div>
                    ` : ''}
                    
                    <p class="explanation-description">${description}</p>
                </div>
                
                <div class="explanation-actions">
                    <button class="btn-explanation" onclick="explanations.viewOverlay('${originalImageUrl}', '${gradcamUrl}', '${title}')">
                        <i class="fas fa-expand"></i>
                        View Full Size
                    </button>
                    <button class="btn-explanation primary" onclick="explanations.downloadExplanation('${gradcamUrl}', '${originalImage}_gradcam')">
                        <i class="fas fa-download"></i>
                        Download
                    </button>
                </div>
            </div>
        `;
    },
    
    bindOverlayEvents: () => {
        // create overlay if it doesn't exist
        if (!document.getElementById('explanationOverlay')) {
            const overlay = document.createElement('div');
            overlay.id = 'explanationOverlay';
            overlay.className = 'explanation-overlay';
            overlay.innerHTML = `
                <div class="explanation-overlay-content">
                    <div class="explanation-overlay-header">
                        <h3 id="overlayTitle">Image Explanation</h3>
                        <button class="explanation-overlay-close" onclick="explanations.closeOverlay()">
                            <i class="fas fa-times"></i>
                        </button>
                    </div>
                    <div class="explanation-comparison">
                        <div class="comparison-image">
                            <h4>Original Image</h4>
                            <img id="overlayOriginal" alt="Original image" />
                        </div>
                        <div class="comparison-image">
                            <h4>Grad-CAM Heatmap</h4>
                            <img id="overlayGradcam" alt="Grad-CAM overlay" />
                        </div>
                    </div>
                </div>
            `;
            document.body.appendChild(overlay);
        }
    },
    
    viewOverlay: (originalUrl, gradcamUrl, title) => {
        const overlay = document.getElementById('explanationOverlay');
        const overlayTitle = document.getElementById('overlayTitle');
        const overlayOriginal = document.getElementById('overlayOriginal');
        const overlayGradcam = document.getElementById('overlayGradcam');
        
        if (overlay && overlayTitle && overlayOriginal && overlayGradcam) {
            overlayTitle.textContent = title;
            overlayOriginal.src = originalUrl;
            overlayGradcam.src = gradcamUrl;
            overlay.classList.add('active');
        }
    },
    
    closeOverlay: () => {
        const overlay = document.getElementById('explanationOverlay');
        if (overlay) {
            overlay.classList.remove('active');
        }
    },
    
    downloadExplanation: (gradcamUrl, filename) => {
        const link = document.createElement('a');
        link.href = gradcamUrl;
        link.download = `${filename}.jpg`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    },
    
    showProgress: (show, message = 'Generating explanations...') => {
        if (elements.explanationProgress) {
            elements.explanationProgress.style.display = show ? 'block' : 'none';
            
            if (show && elements.explanationProgressText) {
                elements.explanationProgressText.textContent = message;
                
                // animate progress bar
                if (elements.explanationProgressFill) {
                    elements.explanationProgressFill.style.width = '0%';
                    setTimeout(() => {
                        elements.explanationProgressFill.style.width = '100%';
                    }, 100);
                }
            }
        }
    },
    
    updateSearchResults: (queryImage, results) => {
        //store query image and results for explanation generation
        AppState.lastQueryImage = queryImage;
        AppState.searchResults = results;
        
        //show explanation button
        if (elements.showExplanationsBtn && results && results.length > 0) {
            elements.showExplanationsBtn.style.display = 'inline-flex';
        } else if (elements.showExplanationsBtn) {
            elements.showExplanationsBtn.style.display = 'none';
        }
        
        //hide explanations section if visible
        if (AppState.explanationsVisible) {
            explanations.hideExplanations();
        }
    }
};

//text search module
const textSearch = {
    init: () => {
        console.log('Initializing text search...');
        textSearch.bindEvents();
        textSearch.checkClipEmbeddingsStatus();
        textSearch.loadCategoryFilter();
        textSearch.setupThresholdSlider();
    },
    
    bindEvents: () => {
        //text search button
        if (elements.textSearchBtn) {
            elements.textSearchBtn.addEventListener('click', textSearch.performSearch);
        }
        
        //enter key in search input
        if (elements.textSearchInput) {
            elements.textSearchInput.addEventListener('keypress', (e) => {
                if (e.key === 'Enter') {
                    textSearch.performSearch();
                }
            });
            
            //search suggestions
            elements.textSearchInput.addEventListener('input', textSearch.handleInputChange);
            elements.textSearchInput.addEventListener('focus', textSearch.showSuggestions);
            elements.textSearchInput.addEventListener('blur', () => {
                setTimeout(() => textSearch.hideSuggestions(), 200);
            });
        }
        
        //example queries
        if (elements.exampleQueries) {
            elements.exampleQueries.forEach(btn => {
                btn.addEventListener('click', (e) => {
                    const query = e.target.getAttribute('data-query');
                    if (elements.textSearchInput) {
                        elements.textSearchInput.value = query;
                        textSearch.performSearch();
                    }
                });
            });
        }
    },
    
    setupThresholdSlider: () => {
        if (elements.textSimilarityThreshold) {
            const updateValue = () => {
                const value = parseFloat(elements.textSimilarityThreshold.value);
                const valueSpan = elements.textSimilarityThreshold.parentNode.querySelector('.range-value');
                if (valueSpan) {
                    valueSpan.textContent = value.toFixed(2);
                }
            };
            
            elements.textSimilarityThreshold.addEventListener('input', updateValue);
            updateValue(); 
        }
    },
    
    checkClipEmbeddingsStatus: async () => {
        try {
            const response = await fetch('/api/embeddings/clip/status');
            const data = await response.json();
            
            AppState.clipEmbeddingsReady = data.text_search_ready;
            
            //show status message
            const statusHtml = textSearch.createStatusMessage(data);
            const textTab = document.getElementById('textTab');
            
            if (textTab) {
                //remove existing status
                const existingStatus = textTab.querySelector('.text-search-status');
                if (existingStatus) {
                    existingStatus.remove();
                }
                
                //add new status at the top
                textTab.insertAdjacentHTML('afterbegin', statusHtml);
            }
            
            //disable/enable search based on status
            if (elements.textSearchBtn) {
                elements.textSearchBtn.disabled = !AppState.clipEmbeddingsReady;
            }
            
        } catch (error) {
            console.error('Failed to check CLIP embeddings status:', error);
            toast.show('Failed to check text search readiness', 'error');
        }
    },
    
    createStatusMessage: (data) => {
        const { total_images, with_clip_embeddings, percentage_complete, text_search_ready } = data;
        
        if (text_search_ready) {
            return `
                <div class="text-search-status">
                    <i class="fas fa-check-circle"></i>
                    <span>Text search is ready! ${with_clip_embeddings}/${total_images} images have CLIP embeddings (${percentage_complete.toFixed(1)}%)</span>
                </div>
            `;
        } else if (total_images === 0) {
            return `
                <div class="text-search-status warning">
                    <i class="fas fa-exclamation-triangle"></i>
                    <span>No images found. Upload some images first to enable text search.</span>
                </div>
            `;
        } else {
            return `
                <div class="text-search-status warning">
                    <i class="fas fa-hourglass-half"></i>
                    <span>Text search not ready. ${with_clip_embeddings}/${total_images} images have CLIP embeddings. 
                    <button class="btn btn-small" onclick="textSearch.generateEmbeddings()">Generate Now</button></span>
                </div>
            `;
        }
    },
    
    generateEmbeddings: async () => {
        try {
            toast.show('Generating CLIP embeddings...', 'info');
            
            const response = await fetch('/api/embeddings/clip/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ force_regenerate: false })
            });
            
            const data = await response.json();
            
            if (response.ok) {
                toast.show('CLIP embeddings generated successfully!', 'success');
                setTimeout(() => {
                    textSearch.checkClipEmbeddingsStatus();
                }, 1000);
            } else {
                throw new Error(data.error || 'Failed to generate embeddings');
            }
            
        } catch (error) {
            console.error('Failed to generate CLIP embeddings:', error);
            toast.show(`Failed to generate embeddings: ${error.message}`, 'error');
        }
    },
    
    loadCategoryFilter: async () => {
        if (!elements.textCategoryFilter) return;
        
        try {
            const response = await fetch('/api/analytics/categories');
            const data = await response.json();
            
            //clear existing options except "All categories"
            elements.textCategoryFilter.innerHTML = '<option value="">All categories</option>';
            
            if (data.categories) {
                data.categories.forEach(category => {
                    const option = document.createElement('option');
                    option.value = category.category;
                    option.textContent = `${category.category} (${category.count})`;
                    elements.textCategoryFilter.appendChild(option);
                });
            }
            
        } catch (error) {
            console.error('Failed to load categories:', error);
        }
    },
    
    handleInputChange: async (e) => {
        const query = e.target.value.trim();
        AppState.textSearchQuery = query;
        
        if (query.length >= 3) {
            await textSearch.loadSuggestions(query);
        } else {
            textSearch.hideSuggestions();
        }
    },
    
    loadSuggestions: async (query) => {
        try {
            const response = await fetch(`/api/search/text/suggestions?q=${encodeURIComponent(query)}`);
            const data = await response.json();
            
            AppState.textSearchSuggestions = data.suggestions || [];
            textSearch.displaySuggestions();
            
        } catch (error) {
            console.error('Failed to load suggestions:', error);
        }
    },
    
    displaySuggestions: () => {
        if (!elements.textSearchSuggestions || AppState.textSearchSuggestions.length === 0) {
            textSearch.hideSuggestions();
            return;
        }
        
        const suggestionsHtml = AppState.textSearchSuggestions
            .slice(0, 5) //show max 5 suggestions
            .map(suggestion => `
                <div class="suggestion-item" onclick="textSearch.selectSuggestion('${suggestion.replace(/'/g, "\\'")}')">${suggestion}</div>
            `).join('');
        
        elements.textSearchSuggestions.innerHTML = suggestionsHtml;
        elements.textSearchSuggestions.classList.add('show');
    },
    
    selectSuggestion: (suggestion) => {
        if (elements.textSearchInput) {
            elements.textSearchInput.value = suggestion;
            AppState.textSearchQuery = suggestion;
        }
        textSearch.hideSuggestions();
        textSearch.performSearch();
    },
    
    showSuggestions: () => {
        if (AppState.textSearchSuggestions.length > 0) {
            elements.textSearchSuggestions.classList.add('show');
        }
    },
    
    hideSuggestions: () => {
        if (elements.textSearchSuggestions) {
            elements.textSearchSuggestions.classList.remove('show');
        }
    },
    
    performSearch: async () => {
        const query = elements.textSearchInput ? elements.textSearchInput.value.trim() : AppState.textSearchQuery;
        
        if (!query) {
            toast.show('Please enter a search query', 'warning');
            return;
        }
        
        if (!AppState.clipEmbeddingsReady) {
            toast.show('Text search is not ready. Please generate CLIP embeddings first.', 'warning');
            return;
        }
        
        const topK = elements.textTopK ? parseInt(elements.textTopK.value) : 10;
        const similarityThreshold = elements.textSimilarityThreshold ? parseFloat(elements.textSimilarityThreshold.value) : 0.1;
        const categoryFilter = elements.textCategoryFilter ? elements.textCategoryFilter.value : '';
        
        AppState.isSearching = true;
        textSearch.updateSearchUI(true);
        
        try {
            console.log(`Performing text search: "${query}"`);
            
            const endpoint = categoryFilter ? '/api/search/text/advanced' : '/api/search/text';
            const requestBody = {
                query: query,
                top_k: topK,
                similarity_threshold: similarityThreshold
            };
            
            if (categoryFilter) {
                requestBody.category_filter = categoryFilter;
                requestBody.confidence_threshold = similarityThreshold;
            }
            
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestBody)
            });
            
            const data = await response.json();
            
            if (response.ok) {
                AppState.textSearchResults = data.results || [];
                textSearch.displayResults(data);
                
                //show results section
                navigation.showSection('search');
                if (elements.resultsSection) {
                    elements.resultsSection.style.display = 'block';
                    elements.resultsSection.scrollIntoView({ behavior: 'smooth' });
                }
                
                toast.show(`Found ${AppState.textSearchResults.length} results for "${query}"`, 'success');
                
            } else {
                throw new Error(data.error || 'Text search failed');
            }
            
        } catch (error) {
            console.error('Text search failed:', error);
            toast.show(`Text search failed: ${error.message}`, 'error');
        } finally {
            AppState.isSearching = false;
            textSearch.updateSearchUI(false);
        }
    },
    
    updateSearchUI: (isSearching) => {
        if (elements.textSearchBtn) {
            elements.textSearchBtn.disabled = isSearching;
            elements.textSearchBtn.innerHTML = isSearching 
                ? '<i class="fas fa-spinner fa-spin"></i> Searching...'
                : '<i class="fas fa-search"></i> Search';
        }
    },
    
    displayResults: (data) => {
        const results = data.results || [];
        const query = data.query || AppState.textSearchQuery;
        
        //update results header
        if (elements.resultsCount) {
            elements.resultsCount.textContent = results.length;
        }
        
        if (elements.searchTime && data.metadata) {
            elements.searchTime.textContent = `${data.metadata.search_time_ms || 0}ms`;
        }
        
        //show query information
        if (elements.queryImageName) {
            elements.queryImageName.textContent = `Text Query: "${query}"`;
        }
        
        if (elements.queryImage) {
            elements.queryImage.style.display = 'none';
        }
        
        //display results grid
        if (elements.resultsGrid) {
            if (results.length === 0) {
                elements.resultsGrid.innerHTML = `
                    <div class="no-results">
                        <i class="fas fa-search"></i>
                        <h3>No results found</h3>
                        <p>Try a different search query or adjust the similarity threshold</p>
                    </div>
                `;
                return;
            }
            
            const resultsHtml = results.map(result => {
                const filename = result.filename || 'unknown.jpg';
                const imageUrl = `http://localhost:5000/static/processed/${filename.replace('.jpg', '_resized.jpg')}`;
                const similarity = (result.similarity_score * 100).toFixed(1);
                
                return `
                    <div class="result-card text-search-result">
                        <div class="text-similarity-score">${similarity}%</div>
                        <div class="result-image-container">
                            <img src="${imageUrl}" alt="${filename}" onerror="this.src='data:image/svg+xml,<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"200\" height=\"200\" viewBox=\"0 0 200 200\"><rect width=\"200\" height=\"200\" fill=\"%23f0f0f0\"/><text x=\"100\" y=\"100\" text-anchor=\"middle\" fill=\"%23999\">No Image</text></svg>'">
                        </div>
                        <div class="result-info">
                            <div class="result-filename">${filename}</div>
                            <div class="result-similarity">Similarity: ${similarity}%</div>
                            ${result.caption ? `<div class="result-caption">${result.caption}</div>` : ''}
                            ${result.category ? `<div class="result-category"><i class="fas fa-tag"></i> ${result.category}</div>` : ''}
                        </div>
                    </div>
                `;
            }).join('');
            
            elements.resultsGrid.innerHTML = resultsHtml;
        }
        
        //store results for potential explanation
        AppState.searchResults = results;
        AppState.lastQueryImage = null; //no query image for text search
    }
};

//colour search module
const colourSearch = {
    init: () => {
        console.log('initializing colour search...');
        colourSearch.bindEvents();
        colourSearch.loadcolourStatistics();
        colourSearch.setupThresholdSlider();
    },
    
    bindEvents: () => {
        //colour search button
        if (elements.colourSearchBtn) {
            elements.colourSearchBtn.addEventListener('click', colourSearch.performSearch);
        }
        
        //colour picker synchronization
        if (elements.colourPicker && elements.colourHex) {
            elements.colourPicker.addEventListener('input', (e) => {
                elements.colourHex.value = e.target.value;
                elements.colourName.value = '';
            });
            
            elements.colourHex.addEventListener('input', (e) => {
                const hex = e.target.value;
                if (/^#[0-9A-F]{6}$/i.test(hex)) {
                    elements.colourPicker.value = hex;
                    elements.colourName.value = '';
                }
            });
        }
        
        //colour name input
        if (elements.colourName) {
            elements.colourName.addEventListener('input', () => {
                if (elements.colourName.value.trim()) {
                    //clear colour picker when typing name
                    elements.colourPicker.value = '#000000';
                    elements.colourHex.value = '#000000';
                }
            });
        }
        
        //colour swatches
        if (elements.colourSwatches) {
            elements.colourSwatches.forEach(swatch => {
                swatch.addEventListener('click', (e) => {
                    const colour = e.target.getAttribute('data-colour');
                    elements.colourPicker.value = colour;
                    elements.colourHex.value = colour;
                    elements.colourName.value = '';
                    colourSearch.performSearch();
                });
            });
        }
    },
    
    setupThresholdSlider: () => {
        if (elements.colourSimilarityThreshold) {
            const updateValue = () => {
                const value = parseFloat(elements.colourSimilarityThreshold.value);
                const valueSpan = elements.colourSimilarityThreshold.parentNode.querySelector('.range-value');
                if (valueSpan) {
                    valueSpan.textContent = value.toFixed(2);
                }
            };
            
            elements.colourSimilarityThreshold.addEventListener('input', updateValue);
            updateValue();
        }
    },
    
    loadcolourStatistics: async () => {
        if (!elements.colourStatistics) return;
        
        try {
            const response = await fetch('/api/colours/statistics');
            const data = await response.json();
            
            if (response.ok && data.statistics) {
                AppState.colourStatistics = data.statistics;
                colourSearch.displaycolourStatistics(data.statistics);
            } else {
                colourSearch.showStatisticsError('failed to load colour statistics');
            }
            
        } catch (error) {
            console.error('failed to load colour statistics:', error);
            colourSearch.showStatisticsError('failed to load colour statistics');
        }
    },
    
    displaycolourStatistics: (stats) => {
        if (!elements.colourStatistics) return;
        
        const { total_images, images_with_colours, colour_coverage_percentage, 
                most_common_colours, average_colours_per_image } = stats;
        
        let commoncoloursHtml = '';
        if (most_common_colours && most_common_colours.length > 0) {
            commoncoloursHtml = `
                <div class="stat-item">
                    <span class="stat-label">most common colours:</span>
                    <div class="common-colours-list">
                        ${most_common_colours.slice(0, 6).map(([colourName, count]) => `
                            <button class="common-colour-chip" onclick="colourSearch.searchBycolourName('${colourName}')">
                                <span class="common-colour-dot" style="background-colour: ${colourSearch.getcolourHex(colourName)};"></span>
                                ${colourName} (${count})
                            </button>
                        `).join('')}
                    </div>
                </div>
            `;
        }
        
        elements.colourStatistics.innerHTML = `
            <h4>colour statistics</h4>
            <div class="stats-content">
                <div class="stat-item">
                    <span class="stat-label">total images:</span>
                    <span class="stat-value">${total_images}</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">with colour data:</span>
                    <span class="stat-value">${images_with_colours} (${colour_coverage_percentage.toFixed(1)}%)</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">avg colours per image:</span>
                    <span class="stat-value">${average_colours_per_image.toFixed(1)}</span>
                </div>
                ${commoncoloursHtml}
                ${images_with_colours < total_images ? `
                    <div class="stat-item">
                        <span class="stat-label">missing colour data:</span>
                        <button class="btn btn-small" onclick="colourSearch.generatecolourData()">analyze colours</button>
                    </div>
                ` : ''}
            </div>
        `;
    },
    
    showStatisticsError: (message) => {
        if (!elements.colourStatistics) return;
        
        elements.colourStatistics.innerHTML = `
            <h4>colour statistics</h4>
            <div class="stats-loading">
                <i class="fas fa-exclamation-triangle"></i>
                <span>${message}</span>
            </div>
        `;
    },
    
    getcolourHex: (colourName) => {
        //basic colour name to hex mapping
        const colourMap = {
            'red': '#ff0000', 'green': '#008000', 'blue': '#0000ff',
            'yellow': '#ffff00', 'orange': '#ffa500', 'purple': '#800080',
            'pink': '#ffc0cb', 'brown': '#a52a2a', 'black': '#000000',
            'white': '#ffffff', 'gray': '#808080', 'grey': '#808080',
            'cyan': '#00ffff', 'magenta': '#ff00ff', 'lime': '#00ff00'
        };
        
        return colourMap[colourName.toLowerCase()] || '#808080';
    },
    
    searchBycolourName: (colourName) => {
        if (elements.colourName) {
            elements.colourName.value = colourName;
            elements.colourPicker.value = colourSearch.getcolourHex(colourName);
            elements.colourHex.value = colourSearch.getcolourHex(colourName);
        }
        colourSearch.performSearch();
    },
    
    generatecolourData: async () => {
        try {
            toast.show('analyzing colours for all images...', 'info');
            
            const response = await fetch('/api/colours/batch', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ force_reanalyze: false })
            });
            
            const data = await response.json();
            
            if (response.ok) {
                toast.show('colour analysis completed successfully!', 'success');
                setTimeout(() => {
                    colourSearch.loadcolourStatistics();
                }, 1000);
            } else {
                throw new Error(data.error || 'failed to analyze colours');
            }
            
        } catch (error) {
            console.error('failed to generate colour data:', error);
            toast.show(`failed to analyze colours: ${error.message}`, 'error');
        }
    },
    
    performSearch: async () => {
        let targetcolour = '';
        
        //determine target colour from inputs
        if (elements.colourName && elements.colourName.value.trim()) {
            targetcolour = elements.colourName.value.trim();
        } else if (elements.colourHex && elements.colourHex.value) {
            targetcolour = elements.colourHex.value;
        } else {
            toast.show('please select a colour or enter a colour name', 'warning');
            return;
        }
        
        const similarityThreshold = elements.colourSimilarityThreshold ? 
            parseFloat(elements.colourSimilarityThreshold.value) : 0.7;
        const topK = elements.colourTopK ? parseInt(elements.colourTopK.value) : 20;
        
        AppState.isSearching = true;
        colourSearch.updateSearchUI(true);
        
        try {
            console.log(`performing colour search: ${targetcolour}`);
            
            const response = await fetch('/api/search/colour', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    colour: targetcolour,
                    similarity_threshold: similarityThreshold,
                    top_k: topK
                })
            });
            
            const data = await response.json();
            
            if (response.ok) {
                AppState.colourSearchResults = data.results || [];
                colourSearch.displayResults(data);
                
                //show results section
                navigation.showSection('search');
                if (elements.resultsSection) {
                    elements.resultsSection.style.display = 'block';
                    elements.resultsSection.scrollIntoView({ behavior: 'smooth' });
                }
                
                toast.show(`found ${AppState.colourSearchResults.length} results for colour ${targetcolour}`, 'success');
                
            } else {
                throw new Error(data.error || 'colour search failed');
            }
            
        } catch (error) {
            console.error('colour search failed:', error);
            toast.show(`colour search failed: ${error.message}`, 'error');
        } finally {
            AppState.isSearching = false;
            colourSearch.updateSearchUI(false);
        }
    },
    
    updateSearchUI: (isSearching) => {
        if (elements.colourSearchBtn) {
            elements.colourSearchBtn.disabled = isSearching;
            elements.colourSearchBtn.innerHTML = isSearching 
                ? '<i class="fas fa-spinner fa-spin"></i> searching...'
                : '<i class="fas fa-palette"></i> search by colour';
        }
    },
    
    displayResults: (data) => {
        const results = data.results || [];
        const targetcolour = data.target_colour || '';
        
        //update results header
        if (elements.resultsCount) {
            elements.resultsCount.textContent = results.length;
        }
        
        //show query information
        if (elements.queryImageName) {
            elements.queryImageName.textContent = `colour search: ${targetcolour}`;
        }
        
        if (elements.queryImage) {
            elements.queryImage.style.display = 'none';
        }
        
        //display results grid
        if (elements.resultsGrid) {
            if (results.length === 0) {
                elements.resultsGrid.innerHTML = `
                    <div class="no-results">
                        <i class="fas fa-palette"></i>
                        <h3>no results found</h3>
                        <p>try a different colour or adjust the similarity threshold</p>
                    </div>
                `;
                return;
            }
            
            const resultsHtml = results.map(result => {
                const filename = result.filename || 'unknown.jpg';
                const imageUrl = `http://localhost:5000/static/processed/${filename.replace('.jpg', '_resized.jpg')}`;
                const similarity = (result.colour_similarity * 100).toFixed(1);
                
                //create colour palette preview
                let paletteHtml = '';
                if (result.all_colours && result.all_colours.length > 0) {
                    paletteHtml = `
                        <div class="colour-palette-preview">
                            ${result.all_colours.slice(0, 5).map(colour => 
                                `<div class="palette-colour" style="background-colour: ${colour.hex};" title="${colour.colour_name}"></div>`
                            ).join('')}
                        </div>
                    `;
                }
                
                return `
                    <div class="result-card colour-search-result">
                        <div class="colour-similarity-score">${similarity}%</div>
                        <div class="result-image-container">
                            <img src="${imageUrl}" alt="${filename}" onerror="this.src='data:image/svg+xml,<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"200\" height=\"200\" viewBox=\"0 0 200 200\"><rect width=\"200\" height=\"200\" fill=\"%23f0f0f0\"/><text x=\"100\" y=\"100\" text-anchor=\"middle\" fill=\"%23999\">no image</text></svg>'">
                            ${paletteHtml}
                        </div>
                        <div class="result-info">
                            <div class="result-filename">${filename}</div>
                            <div class="result-similarity">similarity: ${similarity}%</div>
                            ${result.matching_colour ? `<div class="result-colour">matching: ${result.matching_colour.colour_name}</div>` : ''}
                            ${result.caption ? `<div class="result-caption">${result.caption}</div>` : ''}
                            ${result.category ? `<div class="result-category"><i class="fas fa-tag"></i> ${result.category}</div>` : ''}
                        </div>
                    </div>
                `;
            }).join('');
            
            elements.resultsGrid.innerHTML = resultsHtml;
        }
        
        //store results
        AppState.searchResults = results;
        AppState.lastQueryImage = null;
    }
};

//initialize app
document.addEventListener('DOMContentLoaded', () => {
    //initialize modules
    navigation.init();
    fileUpload.init();
    search.init();
    searchTabs.init();
    textSearch.init();
    colourSearch.init();
    classification.init();
    analytics.init();
    captions.init();
    explanations.init();
    
    //initial state
    navigation.showSection('search');
    search.updateThresholdDisplay();
    
    // show welcome message
    setTimeout(() => {
        toast.show('Welcome to ImageSearch! Upload an image to get started.', 'info', 4000);
    }, 1000);

});

// global functions for inline event handlers
window.fileUpload = fileUpload;
window.textSearch = textSearch;
window.colourSearch = colourSearch;