const AdvancedSearch = {
    config: {
        apiBaseUrl: 'http://localhost:5000/api',
        maxTopK: 50,
        maxSampleSize: 50
    },
    state: {
        currentFilters: {},
        lastSearchResult: null,
        evaluationResults: null,
        availableCategories: []
    },
    
    //initialise advanced search functionality
    init() {
        console.log('🚀 Initializing Advanced Search...');
        this.initAdvancedControls();
        this.loadAvailableCategories();
        this.initEvaluationControls();
        this.initPerformanceAnalytics();
        
        console.log('✅ Advanced Search initialized');
    },
    
    //initialize advanced search controls
    initAdvancedControls() {
        const advancedSearchBtn = document.getElementById('advancedSearchBtn');
        if (advancedSearchBtn) {
            advancedSearchBtn.addEventListener('click', () => this.performAdvancedSearch());
        }
        
        const categorySearchBtn = document.getElementById('categorySearchBtn');
        if (categorySearchBtn) {
            categorySearchBtn.addEventListener('click', () => this.searchByCategory());
        }
        
        const tagsSearchBtn = document.getElementById('tagsSearchBtn');
        if (tagsSearchBtn) {
            tagsSearchBtn.addEventListener('click', () => this.searchByTags());
        }
        
        // similarity threshold slider
        const similaritySlider = document.getElementById('similarityThreshold');
        const rangeValue = document.querySelector('.range-value');
        if (similaritySlider && rangeValue) {
            similaritySlider.addEventListener('input', (e) => {
                rangeValue.textContent = parseFloat(e.target.value).toFixed(2);
            });
        }
        this.initFilterChangeHandlers();
    },
    
    // initialise filter change handlers
    initFilterChangeHandlers() {
        const filterInputs = [
            'topK',
            'similarityThreshold', 
            'categorySelect',
            'confidenceThreshold',
            'tagsInput'
        ];
        
        filterInputs.forEach(id => {
            const element = document.getElementById(id);
            if (element) {
                element.addEventListener('change', () => this.updateCurrentFilters());
            }
        });
    },
    
    //update current filters from form
    updateCurrentFilters() {
        this.state.currentFilters = {
            top_k: parseInt(document.getElementById('topK')?.value || 5),
            similarity_threshold: parseFloat(document.getElementById('similarityThreshold')?.value || 0),
            category_filter: document.getElementById('categorySelect')?.value || null,
            confidence_threshold: parseFloat(document.getElementById('confidenceThreshold')?.value || 0) || null,
            tags_filter: this.parseTagsInput(),
            exclude_query: true
        };
        
        console.log('🔧 Updated filters:', this.state.currentFilters);
    },
    
    //parse tags input
    parseTagsInput() {
        const tagsInput = document.getElementById('tagsInput');
        if (!tagsInput || !tagsInput.value.trim()) return null;
        
        return tagsInput.value
            .split(',')
            .map(tag => tag.trim())
            .filter(tag => tag.length > 0);
    },
    
    //perform advanced search
    async performAdvancedSearch() {
        const fileInput = document.getElementById('searchFileInput');
        if (!fileInput.files[0]) {
            this.showToast('Please select an image first', 'error');
            return;
        }
        
        this.updateCurrentFilters();
        this.showLoading('Performing advanced search...');
        
        try {
            const formData = new FormData();
            formData.append('image', fileInput.files[0]);
            
            // Add filter parameters
            Object.entries(this.state.currentFilters).forEach(([key, value]) => {
                if (value !== null && value !== undefined) {
                    if (key === 'tags_filter' && Array.isArray(value)) {
                        formData.append(key, JSON.stringify(value));
                    } else {
                        formData.append(key, value);
                    }
                }
            });
            
            const response = await fetch(`${this.config.apiBaseUrl}/search/advanced`, {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }
            
            const data = await response.json();
            
            if (data.success) {
                this.state.lastSearchResult = data;
                this.displayAdvancedResults(data);
                this.showToast(`Found ${data.results.length} results`, 'success');
            } else {
                throw new Error(data.error || 'Search failed');
            }
            
        } catch (error) {
            console.error('Advanced search error:', error);
            this.showToast(`Search failed: ${error.message}`, 'error');
        } finally {
            this.hideLoading();
        }
    },
    
    //search by category
    async searchByCategory() {
        const categorySelect = document.getElementById('categorySelect');
        const categoryLimit = document.getElementById('categoryLimit');
        
        if (!categorySelect.value) {
            this.showToast('Please select a category', 'error');
            return;
        }
        
        this.showLoading('Searching by category...');
        
        try {
            const params = new URLSearchParams({
                category: categorySelect.value,
                limit: categoryLimit?.value || 20
            });
            
            const response = await fetch(`${this.config.apiBaseUrl}/search/by_category?${params}`);
            const data = await response.json();
            
            if (data.success) {
                this.displayCategoryResults(data);
                this.showToast(`Found ${data.results.length} images in category "${data.category}"`, 'success');
            } else {
                throw new Error(data.error || 'Category search failed');
            }
            
        } catch (error) {
            console.error('Category search error:', error);
            this.showToast(`Category search failed: ${error.message}`, 'error');
        } finally {
            this.hideLoading();
        }
    },
    
    //search by tags
    async searchByTags() {
        const tagsInput = document.getElementById('tagsInput');
        const tagsLimit = document.getElementById('tagsLimit');
        
        if (!tagsInput.value.trim()) {
            this.showToast('Please enter tags to search for', 'error');
            return;
        }
        
        const tags = this.parseTagsInput();
        if (!tags || tags.length === 0) {
            this.showToast('Please enter valid tags', 'error');
            return;
        }
        
        this.showLoading('Searching by tags...');
        
        try {
            const requestBody = {
                tags: tags,
                limit: parseInt(tagsLimit?.value || 20),
                match_type: 'any'  // can be made configurable
            };
            
            const response = await fetch(`${this.config.apiBaseUrl}/search/by_tags`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestBody)
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.displayTagsResults(data);
                this.showToast(`Found ${data.results.length} images with tags: ${tags.join(', ')}`, 'success');
            } else {
                throw new Error(data.error || 'Tags search failed');
            }
            
        } catch (error) {
            console.error('Tags search error:', error);
            this.showToast(`Tags search failed: ${error.message}`, 'error');
        } finally {
            this.hideLoading();
        }
    },
    
    // load available categories
    async loadAvailableCategories() {
        try {
            const response = await fetch(`${this.config.apiBaseUrl}/categories/available`);
            const data = await response.json();
            
            if (data.success) {
                this.state.availableCategories = data.categories;
                this.populateCategorySelect(data.categories);
                this.updateCategoryStats(data.categories);
            }
            
        } catch (error) {
            console.error('Failed to load categories:', error);
        }
    },
    
    //poopulate category select dropdown
    populateCategorySelect(categories) {
        const categorySelect = document.getElementById('categorySelect');
        if (!categorySelect) return;
        
        //clear existing options except the first one
        const firstOption = categorySelect.firstElementChild;
        categorySelect.innerHTML = '';
        if (firstOption) {
            categorySelect.appendChild(firstOption);
        }
        
        //add category options
        categories.forEach(cat => {
            const option = document.createElement('option');
            option.value = cat.category;
            option.textContent = `${cat.category} (${cat.count})`;
            categorySelect.appendChild(option);
        });
        
        //enable category search button
        const categorySearchBtn = document.getElementById('categorySearchBtn');
        if (categorySearchBtn) {
            categorySearchBtn.disabled = false;
        }
    },
    
    //update category statistics display
    updateCategoryStats(categories) {
        const statsGrid = document.getElementById('categoryStatsGrid');
        if (!statsGrid) return;
        
        const topCategories = categories.slice(0, 6); // Show top 6
        
        statsGrid.innerHTML = topCategories.map(cat => `
            <div class="category-stat-item" data-category="${cat.category}">
                <div class="category-name">${cat.category}</div>
                <div class="category-count">${cat.count} images</div>
            </div>
        `).join('');
        
        //add click handlers
        statsGrid.querySelectorAll('.category-stat-item').forEach(item => {
            item.addEventListener('click', () => {
                const category = item.dataset.category;
                const categorySelect = document.getElementById('categorySelect');
                if (categorySelect) {
                    categorySelect.value = category;
                    this.searchByCategory();
                }
            });
        });
    },
    
    //display advanced search results
    displayAdvancedResults(data) {
        //show results section
        const resultsSection = document.getElementById('results');
        if (resultsSection) {
            resultsSection.style.display = 'block';
        }
        
        // update results info, query image display and results grid
        this.updateResultsInfo(data.results.length, data.metadata.search_time_ms);
        this.updateQueryImageDisplay(data.query_filename);
        this.displayResultsGrid(data.results, 'advanced');
        this.displayFiltersApplied(data.filters_applied);
    },
    
    //display category search results  
    displayCategoryResults(data) {
        
    },
    
    //display tags search results
    displayTagsResults(data) {
        
    },
    
    //show results section
    showResultsSection() {
        
    },
    
    //update results information display
    updateResultsInfo(count, searchTime, additionalInfo = '') {
        const resultsCount = document.getElementById('resultsCount');
        const searchTimeEl = document.getElementById('searchTime');
        
        if (resultsCount) {
            resultsCount.textContent = `${count} results`;
        }
        
        if (searchTimeEl) {
            if (searchTime > 0) {
                searchTimeEl.textContent = `in ${searchTime}ms`;
            } else {
                searchTimeEl.textContent = additionalInfo;
            }
        }
    },
    
    //update query image display
    updateQueryImageDisplay(filename) {

    },
    
    //display results grid
    displayResultsGrid(results, searchType = 'similarity') {
        
    },
    
    //format score based on search type
    formatScore(score, searchType) {
        
    },
    
    //format additional information
    formatAdditionalInfo(result, searchType) {
        
    },
    
    //display filters applied
    displayFiltersApplied(filters) {
        //  could show a summary of applied filters
        console.log('Filters applied:', filters);
    },
    
    // initialise evaluation controls
    initEvaluationControls() {
        const evaluateBtn = document.getElementById('evaluatePrecisionBtn');
        if (evaluateBtn) {
            evaluateBtn.addEventListener('click', () => this.runPrecisionEvaluation());
        }
    },
    
    // run precision@k evaluation
    async runPrecisionEvaluation() {
        const sampleSize = parseInt(document.getElementById('evaluationSampleSize')?.value || 20);
        
        this.showLoading('Running Precision@K evaluation...');
        
        try {
            
        } catch (error) {
            console.error('Evaluation error:', error);
            this.showToast(`Evaluation failed: ${error.message}`, 'error');
        } finally {
            this.hideLoading();
        }
    },
    
    //display evaluation results
    displayEvaluationResults(results) {
        
    },
    
    // initialise performance analytics
    initPerformanceAnalytics() {
        
        // load initial analytics
        this.loadPerformanceAnalytics();
    },
    
    // load performance analytics
    async loadPerformanceAnalytics() {
        
    },
    
    // update various performance metrics displays
    updatePerformanceDisplay(data) {
        this.updateElement('totalImages', data.database_statistics.total_images);
        this.updateElement('categorizedImages', data.database_statistics.categorized_images);
        this.updateElement('uniqueCategories', data.database_statistics.unique_categories);
        this.updateElement('avgSearchTime', `${(data.search_statistics.avg_search_time * 1000).toFixed(0)}ms`);
        this.updateElement('totalSearches', data.search_statistics.total_searches);
    },
    
    // update element content safely
    updateElement(id, content) {
        const element = document.getElementById(id);
        if (element) {
            element.textContent = content;
        }
    },
    
    // utility functions
    showLoading(message = 'Loading...') {
        const loadingOverlay = document.getElementById('loadingOverlay');
        const loadingText = document.getElementById('loadingText');
        
        if (loadingText) loadingText.textContent = message;
        if (loadingOverlay) loadingOverlay.style.display = 'flex';
    },
    
    hideLoading() {
        const loadingOverlay = document.getElementById('loadingOverlay');
        if (loadingOverlay) loadingOverlay.style.display = 'none';
    },
    
    showToast(message, type = 'info') {
        console.log(`${type.toUpperCase()}: ${message}`);
        
        // create toast notification
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.textContent = message;
        
        const container = document.getElementById('toastContainer');
        if (container) {
            container.appendChild(toast);
            
            setTimeout(() => {
                toast.remove();
            }, 5000);
        }
    }
};

// initialise when dom is loaded
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => AdvancedSearch.init());
} else {
    AdvancedSearch.init();
}

