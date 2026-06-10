/* Konstantinos Barkas Dept. Informatics and Telecommunications UOI */

#include "OPSO.h"
#include <omp.h>
#include <random>

/* * Constructor: Ορίζουμε τις παραμέτρους που θα εμφανίζονται στο GUI
 * του Global Optimus και αρχικοποιούμε το χρονόμετρο.
 */
OPSO::OPSO()
{
    before = std::chrono::system_clock::now(); // Έναρξη χρονομέτρησης

    // Λίστα διαθέσιμων μηχανισμών για τον περιορισμό ταχύτητας (3 επιλογές standard_vmax || dynamic_vmax || ipso_vmax)
    QStringList velocity_methods;
    velocity_methods << "standard_vmax" << "dynamic_vmax" << "ipso_vmax";

    // Εγγραφή παραμέτρων στο περιβάλλον του Global Optimus
    addParam(Parameter("opso_velocity_mode", velocity_methods[0], velocity_methods,
                            "Select velocity mechanism"));

    addParam(Parameter("opso_inertia_type", 0, 0, 14, "Inertia type (0-14)"));
    addParam(Parameter("opso_particles", 200, 10, 2000, "Number of particles"));
    addParam(Parameter("opso_maxiters",1000,10,2000,"Maximum number of iterations"));
    addParam(Parameter("opso_w", 2.95, -2.0, 5.0, "Inertia weight start (w)"));
    addParam(Parameter("opso_c1", 2.82, 0.0, 20.0, "Cognitive constant (c1)"));
    addParam(Parameter("opso_c2", 12.5, 0.0, 20.0, "Social constant (c2)"));

    // =========================================================================
    // ΝΗΣΙΑ & PROPAGATION (Παράμετροι)
    // =========================================================================
    addParam(Parameter("prop", 0, 0, 1, "Enable propagation (0 or 1)"));
    addParam(Parameter("localsearchRate", 0.01, 0.00, 1.0, "Localsearch rate"));
    addParam(Parameter("subPopulation", "5", "The number of subelements/islands."));
    addParam(Parameter("propagationRate", "10", "Frequency of propagation (iterations)."));
    addParam(Parameter("propagationNumber", 0, 0, 50, "Number of positions to propagate."));

    // Επιλογές στρατηγικής μετανάστευσης πληθυσμού μεταξύ των νησιών
    QStringList propagationMethodList;
    propagationMethodList << "1to1" << "1toN" << "Nto1" << "NtoN";
    addParam(Parameter("propagationMethod", propagationMethodList[0],
                            propagationMethodList,
                            "Propagation strategy: 1to1, 1toN, Nto1, NtoN"));

    addParam(Parameter("subPopEnable", "1", "Number of subpopulations required to terminate."));
}

/*
 * init: Αρχικοποίηση πληθυσμού, μνήμης και παραμέτρων OpenMP πριν την έναρξη.
 */
void OPSO::init()
{
    termination = terminationMethod.trimmed(); // Λήψη κριτηρίου τερματισμού
    iter = 0; // Μηδενισμός επαναλήψεων

    // Ανάκτηση παραμέτρων από το GUI
    max_iterations = getParam("opso_maxiters").getValue().toInt();
    velocity_mode = getParam("opso_velocity_mode").getValue();
    nParticles = getParam("opso_particles").getValue().toInt();
    w = getParam("opso_w").getValue().toDouble();
    c1 = getParam("opso_c1").getValue().toDouble();
    c2 = getParam("opso_c2").getValue().toDouble();

    prop = getParam("prop").getValue().toInt();
    subPopulation = getParam("subPopulation").getValue().toInt();
    propagationRate = getParam("propagationRate").getValue().toInt();
    propagationNumber = getParam("propagationNumber").getValue().toInt();
    propagationMethod = getParam("propagationMethod").getValue();
    localsearchRate = getParam("localsearchRate").getValue().toDouble();

    // Επεξεργασία συνθήκης τερματισμού για υποπληθυσμούς
    subPopEnableStr = getParam("subPopEnable").getValue().trimmed();

    if (subPopEnableStr.compare("ANY", Qt::CaseInsensitive) == 0) {
        subPopEnable = 1;
    } else if (subPopEnableStr.compare("MAJORITY", Qt::CaseInsensitive) == 0) {
        subPopEnable = subPopulation / 2;
        if (subPopEnable <= 0) subPopEnable = 1;
    } else if (subPopEnableStr.compare("ALL", Qt::CaseInsensitive) == 0) {
        subPopEnable = subPopulation;
    } else {
        bool ok = false;
        int value = subPopEnableStr.toInt(&ok);
        if (ok) subPopEnable = value;
        else subPopEnable = 1;
    }

    methodLogger->printMessage(QString("Επιλέχθηκε ως μηχανισμός ταχύτητας: ") + velocity_mode);

    // Ρύθμιση OpenMP για παράλληλη επεξεργασία νησιών
    threads = subPopulation;
    if (threads <= 0) threads = 1;

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    methodLogger->printMessage(QString("Ρυθμίστηκε για εκτέλεση με %1 νήματα").arg(threads));

    inertia_type = getParam("opso_inertia_type").getValue().toInt();
    methodLogger->printMessage(QString("Χρήση Inertia Type %1").arg(inertia_type));

    // Ανάκτηση διαστάσεων και ορίων πεδίου αναζήτησης
    int dimension = myProblem->getDimension();
    lb = myProblem->getLeftMargin();
    ub = myProblem->getRightMargin();

    // Δέσμευση μνήμης για τους υποπληθυσμούς
    sub_size = nParticles / subPopulation;
    bestF2x.resize(subPopulation, 1e+100);
    bestF2xOld.resize(subPopulation, 1e+100);
    bestSamply.resize(subPopulation, std::vector<double>(dimension, 0.0));

    // Αρχικοποίηση αντικειμένων τερματισμού για κάθε νήμα
    threadDoublebox.resize(subPopulation);
    threadSimilarity.resize(subPopulation);
    for (int k = 0; k < subPopulation; k++) {
        threadDoublebox[k].init();
        threadSimilarity[k].init();
        threadSimilarity[k].setSimilarityIterations(50);
    }

    // Προετοιμασία γεννητριών τυχαίων αριθμών για κάθε σωματίδιο (thread-safe)
    cell_gen.resize(nParticles);
    std::random_device rd;
    for (int i = 0; i < nParticles; ++i) {
        cell_gen[i].seed(rd());
    }
    besty = 1e30;
    bestx.resize(dimension);

    // Αρχικοποίηση πινάκων κατάστασης σμήνους
    x.resize(nParticles, std::vector<double>(dimension));
    v.resize(nParticles, std::vector<double>(dimension));
    pbest.resize(nParticles, std::vector<double>(dimension));
    fitness.resize(nParticles, 1e30);
    pbest_fitness.resize(nParticles, 1e30);

    // Αρχική δειγματοληψία του χώρου
    sampleFromProblem(nParticles, x, fitness);

    // Αρχικοποίηση προσωπικών καλύτερων θέσεων (pbest) παράλληλα
    #pragma omp parallel for
    for (int i = 0; i < nParticles; ++i) {
        pbest[i] = x[i];
        pbest_fitness[i] = fitness[i];
        for (int d = 0; d < dimension; ++d) {
            v[i][d] = 0.0; // Μηδενική αρχική ταχύτητα
        }
    }

    // Εύρεση αρχικού καλύτερου σωματιδίου ανά νησίδα
    for (int k = 0; k < subPopulation; k++) {
        updateLeadersForSubpop(k);
        if (bestF2x[k] < besty) {
            besty = bestF2x[k];
            bestx = bestSamply[k];
        }
    }

    // Αρχικοποίηση μεταβλητών ελέγχου στασιμότητας για τον αλγόριθμο iPso
    prev_fitness_sum = 0.0;
    S_delta = 0;
}

/*
 * step: Κύριος βρόχος του αλγορίθμου. Υλοποιεί την κίνηση των σωματιδίων,
 * την αξιολόγηση και τους μηχανισμούς διασποράς (propagation).
 */
void OPSO::step()
{
    int dim = myProblem->getDimension();

    // Υπολογισμός γραμμικής μεταβολής βάρους αδράνειας (Inertia Weight)
    double w_start = w;
    double w_end   = -0.1;
    double current_w = w_start - (((w_start - w_end) * (double)iter) / (double)max_iterations);

    // Έλεγχος στασιμότητας (S_delta) για τον μηχανισμό iPso (σειριακά πριν τα νήματα)
    if (velocity_mode == "ipso_vmax" && this->inertia_type == 14)
    {
        double current_fitness_sum = 0.0;
        for (int i = 0; i < nParticles; i++) {
            current_fitness_sum += std::fabs(fitness[i]);
        }

        if (iter == 0) {
            prev_fitness_sum = current_fitness_sum;
        }

        double delta_iter = std::fabs(current_fitness_sum - prev_fitness_sum);
        prev_fitness_sum = current_fitness_sum;

        if (iter > 0 && delta_iter == 0.0) {
            S_delta += 1; // Αύξηση μετρητή στασιμότητας
        }
    }

    // Αποθήκευση ιστορικού καλύτερων λύσεων πριν την τρέχουσα επανάληψη
    for (int k = 0; k < subPopulation; k++) {
        bestF2xOld[k] = bestF2x[k];
    }

    // Παράλληλος βρόχος ανά νησίδα (OpenMP)
    #pragma omp parallel for num_threads(subPopulation)
    for (int k = 0; k < subPopulation; k++)
    {
        int start = k * sub_size;
        int end = std::min(start + sub_size, nParticles);

        // Αξιολόγηση fitness και ενημέρωση προσωπικών/παγκόσμιων καλύτερων
        for (int i = start; i < end; i++)
        {
            double fit;
            #pragma omp critical(statfunmin_eval)
            {
                fit = myProblem->statFunmin(x[i]);
            }
            fitness[i] = fit;

            if (fit < pbest_fitness[i]) {
                pbest_fitness[i] = fit;
                pbest[i] = x[i];
            }

            if (fit < besty) {
                #pragma omp critical(gbest_update)
                {
                    if (fit < besty) {
                        besty = fit;
                        bestx.assign(x[i].begin(), x[i].end());
                    }
                }
            }
        }

        // Κανονική κατανομή για στοχαστική συμπεριφορά
        std::normal_distribution<double> normal_dist(0.0, 1.0);

        for (int i = start; i < end; ++i)
        {
            for (int j = 0; j < dim; ++j)
            {
                double r1, r2;
                // Παραγωγή τυχαίων τιμών r1, r2 εντός ορίων [-2, 2]
                do { r1 = normal_dist(cell_gen[i]); } while (r1 < -2.0 || r1 > 2.0);
                do { r2 = normal_dist(cell_gen[i]); } while (r2 < -2.0 || r2 > 2.0);

                r1 = std::fabs(r1);
                r2 = std::fabs(r2);

                // Ενημέρωση ταχύτητας σωματιδίου
                v[i][j] = current_w * v[i][j] +
                          c1 * r1 * (pbest[i][j] - x[i][j]) +
                          c2 * r2 * (bestSamply[k][j] - x[i][j]);

                // Εφαρμογή διαφορετικών μηχανισμών ορίου ταχύτητας (Vmax)
                if (velocity_mode == "standard_vmax") {
                    double vmax = 13.2;
                    if (v[i][j] >  vmax) v[i][j] =  vmax;
                    if (v[i][j] < -vmax) v[i][j] = -vmax;
                }
                else if (velocity_mode == "dynamic_vmax") {
                    double range = ub[j] - lb[j];
                    double progress = (double)iter / (double)max_iterations;
                    double dynamic_v_max = (0.2 * range) * (1.0 - 0.5 * progress);
                    if (v[i][j] >  dynamic_v_max) v[i][j] =  dynamic_v_max;
                    if (v[i][j] < -dynamic_v_max) v[i][j] = -dynamic_v_max;
                }
                else if (velocity_mode == "ipso_vmax") {
                    double ipso_w = calculateInertia(this->inertia_type, iter, max_iterations);
                    const double c1_ipso = 1.0;
                    const double c2_ipso = 1.0;
                    v[i][j] = ipso_w * v[i][j] +
                              r1 * c1_ipso * (pbest[i][j] - x[i][j]) +
                              r2 * c2_ipso * (bestSamply[k][j] - x[i][j]);
                }

                x[i][j] += v[i][j]; // Ενημέρωση θέσης

                // Επιβολή ορίων χώρου αναζήτησης
                if (x[i][j] < lb[j]) {
                    x[i][j] = lb[j];
                    v[i][j] = 0.0;
                } else if (x[i][j] > ub[j]) {
                    x[i][j] = ub[j];
                    v[i][j] = 0.0;
                }
            }
        }
    } 

    // Ενημέρωση τοπικών ηγετών νησίδων
    for (int k = 0; k < subPopulation; k++) {
        updateLeadersForSubpop(k);
    }

    // Διαχείριση μετανάστευσης (Propagation) αν ενεργοποιηθεί
    if (prop && subPopulation > 1 && (iter % propagationRate == 0)) {
        propagate();
        for (int k = 0; k < subPopulation; k++) {
            updateLeadersForSubpop(k);
        }
    }

    // Εφαρμογή Τοπικής Αναζήτησης (Local Search) βάσει πιθανότητας
    double r = (double)std::rand() / (double)RAND_MAX;
    if (r < localsearchRate) {
        #pragma omp critical(gbest_update)
        {
            double local_search_fit = localSearch(bestx);
            if (local_search_fit < besty) {
                besty = local_search_fit;
            }
        }
    }

    iter++; // Αύξηση μετρητή επαναλήψεων
}

// Εύρεση του καλύτερου σωματιδίου μέσα σε συγκεκριμένη νησίδα k
void OPSO::updateLeadersForSubpop(int k)
{
    int start = k * sub_size;
    int end = std::min(start + sub_size, nParticles);
    if (end <= start) return;

    double min_fit = 1e+30;
    int best_idx = start;

    for (int i = start; i < end; ++i) {
        if (fitness[i] < min_fit) {
            min_fit = fitness[i];
            best_idx = i;
        }
    }

    bestF2x[k] = min_fit;
    bestSamply[k] = x[best_idx]; // Ενημέρωση θέσης ηγέτη νησίδας
}

// Επιλογή και δρομολόγηση της στρατηγικής μετανάστευσης (Propagation)
void OPSO::propagate()
{
    if (propagationMethod == "1to1") {
        int sender = rand() % subPopulation;
        int receiver;
        do { receiver = rand() % subPopulation; } while (receiver == sender);
        propagateBetween(sender, receiver);
    }
    else if (propagationMethod == "1toN") {
        int sender = rand() % subPopulation;
        for (int receiver = 0; receiver < subPopulation; ++receiver) {
            if (receiver != sender) propagateBetween(sender, receiver);
        }
    }
    else if (propagationMethod == "Nto1") {
        int receiver = rand() % subPopulation;
        for (int sender = 0; sender < subPopulation; ++sender) {
            if (sender != receiver) propagateBetween(sender, receiver);
        }
    }
    else if (propagationMethod == "NtoN") {
        for (int sender = 0; sender < subPopulation; ++sender) {
            for (int receiver = 0; receiver < subPopulation; ++receiver) {
                if (sender != receiver) propagateBetween(sender, receiver);
            }
        }
    }
}

// Εκτέλεση ανταλλαγής λύσεων: Αντικατάσταση των χειρότερων του receiver 
// με τις καλύτερες του sender
void OPSO::propagateBetween(int sender, int receiver)
{
    int senderStart = sender * sub_size;
    int senderEnd = std::min(senderStart + sub_size, nParticles);
    int receiverStart = receiver * sub_size;
    int receiverEnd = std::min(receiverStart + sub_size, nParticles);

    // Ταξινόμηση fitness για εύρεση καλύτερων από sender
    std::vector<std::pair<double, int>> senderFitnessIndex;
    for (int i = senderStart; i < senderEnd; ++i) {
        senderFitnessIndex.emplace_back(fitness[i], i);
    }
    std::sort(senderFitnessIndex.begin(), senderFitnessIndex.end());

    // Ταξινόμηση fitness για εύρεση χειρότερων από receiver
    std::vector<std::pair<double, int>> receiverFitnessIndex;
    for (int i = receiverStart; i < receiverEnd; ++i) {
        receiverFitnessIndex.emplace_back(fitness[i], i);
    }
    std::sort(receiverFitnessIndex.begin(), receiverFitnessIndex.end(), std::greater<>());

    // Αντιγραφή δεδομένων (αντικατάσταση)
    for (int i = 0; i < propagationNumber; ++i) {
        if (i >= (int)senderFitnessIndex.size() || i >= (int)receiverFitnessIndex.size())
            break;

        int bestIndex = senderFitnessIndex[i].second;
        int worstIndex = receiverFitnessIndex[i].second;

        x[worstIndex] = x[bestIndex];
        v[worstIndex] = v[bestIndex];
        fitness[worstIndex] = fitness[bestIndex];
        pbest[worstIndex] = pbest[bestIndex];
        pbest_fitness[worstIndex] = pbest_fitness[bestIndex];
    }
}

// Υπολογισμός δυναμικής αδράνειας (Inertia) βάσει επιλεγμένου τύπου
double OPSO::calculateInertia(int type, int current_iter, int max_iter) {
    double g = (double)current_iter / (double)max_iter;
    double w = 0.7;
    double R = (double)std::rand() / (double)RAND_MAX;

    switch (type) {
        case 0:  w = 0.9 - g * (0.9 - 0.4); break;
        case 1:  w = 0.4 + 0.5 * std::exp(-10.0 * g); break;
        case 2:  w = 0.9 - (0.5 * g); break;
        case 3:  w = 0.7; break;
        case 4:  w = 0.5 + 0.4 * std::cos(M_PI * g); break;
        case 5:  w = 0.4 + 0.5 / (1.0 + std::exp(10.0 * (g - 0.5))); break;
        case 6:  w = 0.4 + 0.5 * R; break;
        case 7:  w = 0.9 * std::pow(0.5, g); break;
        case 8:  w = 0.9 - 0.5 * std::sin(g * 3.14159); break;
        case 9:  w = 0.4 + 0.5 * (R > 0.5 ? 1.0 : 0.0); break;
        case 10: w = 0.4 + 0.5 * std::fabs(std::sin(20.0 * g)); break;
        case 11: w = 0.9 - g * (0.7) - 0.1 * std::sin(10.0 * g); break;
        case 12: w = 0.1 + 0.5 * (R + 0.5) * std::exp(-2.0 * g); break;
        case 13: w = 0.9 - 0.5 * std::pow(g, 2); break;
        case 14: {
            double w_max = 0.9;
            double w_min = 0.4;
            double C_delta = 1.0;
            if (current_iter > 0) {
                C_delta = (double)S_delta / (double)current_iter;
            }
            if (C_delta == 0.0) C_delta = 1.0;
            w = w_max - ((double)current_iter / C_delta) * (w_max - w_min);
            if (w > w_max) w = w_max;
            if (w < w_min) w = w_min;
            break;
        }
        default: w = 0.7; break;
    }
    return w;
}

// Getters και Setters για τις απαιτήσεις του Optimizer 
void OPSO::setFitness(int index, double f) { if(index >= 0 && index < nParticles) fitness[index] = f; }
double OPSO::getFitness(int index) const { return fitness[index]; }
std::vector<double> OPSO::getGenome(int index) const { return x[index]; }
double OPSO::getBestFitness() const { return besty; }
std::vector<double> OPSO::getBestPosition() const { return bestx; }

// Έλεγχος συνθηκών τερματισμού για όλες τις νησίδες
bool OPSO::terminated()
{
    int finished_subpops = 0;
    for (int i = 0; i < subPopulation; i++)
    {
        if (checkSubCluster(i))
            finished_subpops++;
    }

    if (iter >= max_iterations) return true; // Τερματισμός λόγω ορίου επαναλήψεων

    return finished_subpops >= subPopEnable;
}

// Ειδικός έλεγχος σύγκλισης για συγκεκριμένη νησίδα
bool OPSO::checkSubCluster(int subCluster)
{
    const int miniters = 20;
    if (iter < miniters) return false;

    double diff = std::fabs(bestF2xOld.at(subCluster) - bestF2x.at(subCluster));

    // Έλεγχος μέσω Similarity ή DoubleBox με βάση τη ρύθμιση
    if (termination.compare("Similarity", Qt::CaseInsensitive) == 0 && threadSimilarity[subCluster].terminate(diff))
    {
        methodLogger->printMessage(QString(">>> Νησί %1 τερμάτισε με SIMILARITY στο iter=%2 με diff=%3")
                                   .arg(subCluster).arg(iter).arg(diff));
        return true;
    }

    if (termination.compare("DoubleBox", Qt::CaseInsensitive) == 0 && threadDoublebox[subCluster].terminate(diff))
    {
        methodLogger->printMessage(QString(">>> Νησί %1 τερμάτισε με DOUBLEBOX στο iter=%2 με diff=%3")
                                   .arg(subCluster).arg(iter).arg(diff));
        return true;
    }

    if (iter >= max_iterations) return true;

    return false;
}

// Ενέργειες μετά τον τερματισμό
void OPSO::done()
{
    besty = localSearch(bestx); // Τελική βελτίωση λύσης

    after = std::chrono::system_clock::now(); // Τέλος χρονομέτρησης
    auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(after - before);
    methodLogger->printMessage(QString("Συνολικός Χρόνος Εκτέλεσης: %1 sec").arg((double)milliseconds.count() / 1000.0));
}

// Εκτύπωση κατάστασης για debugging
void OPSO::showDebug()
{
    methodLogger->printMessage(
        QString::asprintf("Iter=%4d BEST VALUE=%10.4lf", iter, besty));
}

// Καθαρισμός μνήμης κατά την καταστροφή του αντικειμένου
OPSO::~OPSO()
{
    x.clear();
    v.clear();
    pbest.clear();
    fitness.clear();
    pbest_fitness.clear();

    bestF2x.clear();
    bestF2xOld.clear();
    bestSamply.clear();
    threadSimilarity.clear();
    threadDoublebox.clear();
}
