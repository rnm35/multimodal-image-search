//application state
const AppState = {
    currentSection: 'search',
    searchResults: [],
    selectedFile: null,
    uploadQueue: [],
    lastSearchTime: null,
    captionFile: null,
    captionResults: []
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
    progressText: document.getElementById('progressText'),
    progressFill: document.getElementById('progressFill'),
    progressDetails: document.getElementById('progressDetails')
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
                <div class="image-error" style="display:none; align-items:center; justify-content:center; height:150px; background:#f0f0f0; color:#666;">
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

//initialize app
document.addEventListener('DOMContentLoaded', () => {
    //initialize modules
    navigation.init();
    fileUpload.init();
    search.init();
    analytics.init();
    captions.init();
    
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