//application state
const AppState = {
    currentSection: 'search'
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
    similarityThreshold: document.getElementById('similarityThreshold'),
    rangeValue: document.querySelector('.range-value'),
    
    //upload elements
    uploadArea: document.getElementById('uploadArea'),
    uploadFileInput: document.getElementById('uploadFileInput')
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
            alert('Please select an image file');
            return;
        }
        
        console.log('Search file selected:', file.name);
        elements.searchBtn.disabled = false;
        //
    },
    
    handleUploadFiles: (files) => {
        const imageFiles = Array.from(files).filter(file => file.type.startsWith('image/'));
        console.log('Upload files selected:', imageFiles.map(f => f.name));
        //queue functionality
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
    
    performSearch: () => {
        console.log('Search button test');
        // search functionality 
    }
};

//initialize app
document.addEventListener('DOMContentLoaded', () => {
    //initialize modules
    navigation.init();
    fileUpload.init();
    search.init();
    
    //initial state
    navigation.showSection('search');
    search.updateThresholdDisplay();
}); 