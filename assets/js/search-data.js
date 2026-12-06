// get the ninja-keys element
const ninja = document.querySelector('ninja-keys');

// add the home and posts menu items
ninja.data = [{
    id: "nav-about",
    title: "About",
    section: "Navigation",
    handler: () => {
      window.location.href = "/";
    },
  },{id: "nav-blog",
          title: "blog",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/blog/";
          },
        },{id: "nav-publications",
          title: "Publications",
          description: "List of selected short-author papers in reversed chronological order.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/publications/";
          },
        },{id: "nav-cv",
          title: "CV",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/cv/";
          },
        },{id: "post-prd-reviewer-excellence-award",
        
          title: "PRD Reviewer Excellence Award",
        
        description: "2026 PRD Reviewer Excellence Award",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/award/";
          
        },
      },{id: "post-visit-at-aei",
        
          title: "Visit at AEI",
        
        description: "Seminar and visit at the Albert Einstein Institute (Potsdam)",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/aei/";
          
        },
      },{id: "post-seminar-at-the-university-of-virginia",
        
          title: "Seminar at the University of Virginia",
        
        description: "Seminar at the University of Virginia about horizon fluxes on non-circularized orbits",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/uva/";
          
        },
      },{id: "post-einstein-telescope-ecs-workshop",
        
          title: "Einstein Telescope ECS Workshop",
        
        description: "Talk and panelist at the ET ECS Workshop",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/ET/";
          
        },
      },{id: "post-vibin-39-and-hopinn",
        
          title: "Vibin&#39; and HOPINN",
        
        description: "A Holiday project, part 1?",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/TurkeyVibes/";
          
        },
      },{id: "post-seminar-in-syracuse",
        
          title: "Seminar in Syracuse",
        
        description: "Seminar in Syracuse about modeling mergers of black holes on generic orbits.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/Syracuse/";
          
        },
      },{id: "post-np3m-k-12-teaching-teachers-about-neutron-stars",
        
          title: "NP3M K-12 - Teaching teachers about neutron stars",
        
        description: "Teaching teachers about neutron stars",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/NP3M-K12/";
          
        },
      },{id: "books-the-godfather",
          title: 'The Godfather',
          description: "",
          section: "Books",handler: () => {
              window.location.href = "/books/the_godfather/";
            },},{id: "news-version-0-0-1-of-my-personal-website-is-finally-online-hello-world-sparkles",
          title: 'Version 0.0.1 of my personal website is finally online: hello world! :sparkles:',
          description: "",
          section: "News",},{id: "news-after-four-years-in-jena-i-am-ph-inally-done-it-s-dr-gamba-now",
          title: 'After four years in Jena, I am Ph-inally Done! It’s Dr. Gamba now~...',
          description: "",
          section: "News",},{id: "news-i-received-the-rohde-schwarz-faculty-prize-for-best-doctoral-disseration-a-great-honor",
          title: 'I received the Rohde-Schwarz faculty prize for best doctoral disseration. A great honor!...',
          description: "",
          section: "News",},{id: "news-time-to-pack-goodbye-penn-state-hello-berkeley",
          title: 'Time to pack: goodbye Penn State, hello Berkeley!',
          description: "",
          section: "News",},{id: "projects-project-1",
          title: 'project 1',
          description: "with background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/1_project/";
            },},{id: "projects-project-2",
          title: 'project 2',
          description: "a project with a background image and giscus comments",
          section: "Projects",handler: () => {
              window.location.href = "/projects/2_project/";
            },},{id: "projects-project-3-with-very-long-name",
          title: 'project 3 with very long name',
          description: "a project that redirects to another website",
          section: "Projects",handler: () => {
              window.location.href = "/projects/3_project/";
            },},{id: "projects-project-4",
          title: 'project 4',
          description: "another without an image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/4_project/";
            },},{id: "projects-project-5",
          title: 'project 5',
          description: "a project with a background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/5_project/";
            },},{id: "projects-project-6",
          title: 'project 6',
          description: "a project with no image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/6_project/";
            },},{id: "projects-project-7",
          title: 'project 7',
          description: "with background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/7_project/";
            },},{id: "projects-project-8",
          title: 'project 8',
          description: "an other project with a background image and giscus comments",
          section: "Projects",handler: () => {
              window.location.href = "/projects/8_project/";
            },},{id: "projects-project-9",
          title: 'project 9',
          description: "another project with an image 🎉",
          section: "Projects",handler: () => {
              window.location.href = "/projects/9_project/";
            },},{
        id: 'social-email',
        title: 'email',
        section: 'Socials',
        handler: () => {
          window.open("mailto:%72%6F%73%73%65%6C%6C%61.%67%61%6D%62%61@%73%6E%73.%69%74", "_blank");
        },
      },{
        id: 'social-github',
        title: 'GitHub',
        section: 'Socials',
        handler: () => {
          window.open("https://github.com/RoxGamba", "_blank");
        },
      },{
        id: 'social-inspire',
        title: 'Inspire HEP',
        section: 'Socials',
        handler: () => {
          window.open("https://inspirehep.net/authors/1802033", "_blank");
        },
      },{
        id: 'social-linkedin',
        title: 'LinkedIn',
        section: 'Socials',
        handler: () => {
          window.open("https://www.linkedin.com/in/rossella-gamba-3553b83a4", "_blank");
        },
      },{
        id: 'social-orcid',
        title: 'ORCID',
        section: 'Socials',
        handler: () => {
          window.open("https://orcid.org/0000-0001-7239-0659", "_blank");
        },
      },{
        id: 'social-x',
        title: 'X',
        section: 'Socials',
        handler: () => {
          window.open("https://twitter.com/RoxGamba", "_blank");
        },
      },{
      id: 'light-theme',
      title: 'Change theme to light',
      description: 'Change the theme of the site to Light',
      section: 'Theme',
      handler: () => {
        setThemeSetting("light");
      },
    },
    {
      id: 'dark-theme',
      title: 'Change theme to dark',
      description: 'Change the theme of the site to Dark',
      section: 'Theme',
      handler: () => {
        setThemeSetting("dark");
      },
    },
    {
      id: 'system-theme',
      title: 'Use system default theme',
      description: 'Change the theme of the site to System Default',
      section: 'Theme',
      handler: () => {
        setThemeSetting("system");
      },
    },];
