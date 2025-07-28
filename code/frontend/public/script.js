//application state
const AppState = {
    currentSection: 'search',
    searchResults: [],
    selectedFile: null,
    uploadQueue: []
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
    toastContainer: document.getElementById('toastContainer')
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
        
        // process each item
        for (let i = 0; i < AppState.uploadQueue.length; i++) {
            const item = AppState.uploadQueue[i];
            item.status = 'uploading';
            fileUpload.updateQueueDisplay();
            
            console.log(`Uploading ${item.name}...`);
            
            // simulate upload delay
            await new Promise(resolve => setTimeout(resolve, 1000 + Math.random() * 2000));
            
            item.status = 'completed';
            fileUpload.updateQueueDisplay();
        }
        
        loading.hide();
        toast.show(`Successfully uploaded ${AppState.uploadQueue.length} images`, 'success');
        console.log(`Successfully uploaded ${AppState.uploadQueue.length} images`);
        
        // re-enable actions
        if (elements.startUpload) elements.startUpload.disabled = false;
        if (elements.clearQueue) elements.clearQueue.disabled = false;
        
        // clear queue after upload
        setTimeout(() => {
            fileUpload.clearUploadQueue();
        }, 2000);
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
        
        // simulate search delay
        await new Promise(resolve => setTimeout(resolve, 1500));
        
        // mock results
        const mockResults = search.generateMockResults(topK);
        AppState.searchResults = mockResults;
        
        search.displayResults(mockResults);
        navigation.showSection('results');
        
        loading.hide();
        toast.show(`Found ${mockResults.length} similar images`, 'success');
        
        console.log(`Search completed: Found ${mockResults.length} results`);
    },
    
    //temporary mock results
    generateMockResults: (count) => {
        const mockImages = [
            { name: '0.jpg', similarity: 0.967 },
            { name: '23.jpg', similarity: 0.245 },
            { name: '35.jpg', similarity: 0.189 },
            { name: '42.jpg', similarity: 0.156 },
            { name: '17.jpg', similarity: 0.134 },
            { name: '8.jpg', similarity: 0.098 },
            { name: '51.jpg', similarity: 0.087 },
            { name: '29.jpg', similarity: 0.076 }
        ];
        
        return mockImages.slice(0, count).map((img, index) => ({
            id: index + 1,
            filename: img.name,
            similarity_score: img.similarity,
            rank: index + 1,
            filepath: `../data/processed/${img.name.replace('.jpg', '_resized.jpg')}`,
            // placeholder images - remove later
            imageUrl: `https://picsum.photos/280/200?random=${index + 1}`
        }));
    },
    
    displayResults: (results) => {
        if (!elements.resultsCount || !elements.searchTime || !elements.resultsGrid) {
            return;
        }
        
        elements.resultsCount.textContent = `${results.length} results`;
        elements.searchTime.textContent = `in ${245 + Math.floor(Math.random() * 200)}ms`;
        
        elements.resultsGrid.innerHTML = results.map(result => `
            <div class="result-card">
                <img src="${result.imageUrl}" alt="${result.filename}" class="result-image">
                <div class="result-info">
                    <div class="result-filename">${result.filename}</div>
                    <div class="result-similarity">
                        <span>Rank #${result.rank}</span>
                        <span class="similarity-score">${(result.similarity_score * 100).toFixed(1)}%</span>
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

//initialize app
document.addEventListener('DOMContentLoaded', () => {
    //initialize modules
    navigation.init();
    fileUpload.init();
    search.init();
    analytics.init();
    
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