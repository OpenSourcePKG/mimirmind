import './styles.css';
import {AdminApp} from './App/AdminApp.js';
import {ColorScheme} from './Ui/ColorScheme.js';

ColorScheme.init();

void new AdminApp().start();
