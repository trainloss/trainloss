/** Where the theme choice is kept. Absent means follow the system. */
export const THEME_STORAGE_KEY = 'trainloss-theme';

/** Runs before the page paints, so a stored theme never flashes the other one first. */
export const THEME_SCRIPT = `try{var t=localStorage.getItem('${THEME_STORAGE_KEY}');if(t==='light'||t==='dark')document.documentElement.setAttribute('data-theme',t)}catch(e){}`;
