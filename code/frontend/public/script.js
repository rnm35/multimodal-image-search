//application state
const AppState = {
    currentSection: 'search'
};

//DOM elements
const elements = {
    navLinks: document.querySelectorAll('.nav-link'),
    navToggle: document.querySelector('.nav-toggle'),
    navMenu: document.querySelector('.nav-menu')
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

//initialize app
document.addEventListener('DOMContentLoaded', () => {
    navigation.init();
    
    navigation.showSection('search');

}); 