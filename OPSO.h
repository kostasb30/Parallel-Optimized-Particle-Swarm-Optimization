#include <chrono> // Απαραίτητο για το std::chrono::time_point
#include <QString> // Απαραίτητο για τη χρήση τύπων QString

/*
  Κλάση OPSO: Υλοποίηση ενός αλγορίθμου Swarm Optimization (Particle Swarm Optimization).
  Κληρονομεί από την κλάση Optimizer για συμβατότητα με το framework Global Optimus.
*/
class OPSO : public Optimizer
{
private:
    // --- Χρονισμός ---
    std::chrono::time_point<std::chrono::system_clock> before, after; // Χρονικά σημεία για μέτρηση απόδοσης

    // --- Παράμετροι Εκτέλεσης ---
    QString velocity_mode; // Καθορίζει τον τρόπο υπολογισμού της ταχύτητας σωματιδίων
    int inertia_type;      // Τύπος μείωσης αδράνειας (π.χ. γραμμική, μη γραμμική)
    int threads;           // Αριθμός νημάτων για παράλληλη επεξεργασία
    std::vector<double> lb, ub; // Όρια αναζήτησης: Lower Bound (lb) και Upper Bound (ub)
    
    // --- Κατάσταση Βέλτιστης Λύσης ---
    double besty;                // Η καλύτερη τιμή fitness που βρέθηκε παγκοσμίως
    std::vector<double> bestx;   // Η θέση που αντιστοιχεί στο besty
    std::vector<double> fitness; // Τρέχουσες τιμές fitness για κάθε σωματίδιο

    double prev_fitness_sum; // Κρατάει το άθροισμα fitness της προηγούμενης επανάληψης για έλεγχο σύγκλισης
    int S_delta;             // Παγκόσμιος μετρητής στασιμότητας (stagnation)

    // --- Παράμετροι Νησιών  ---
    int subPopulation;      // Ενεργοποίηση/Αριθμός υποπληθυσμών
    int sub_size;           // Μέγεθος κάθε υποπληθυσμού
    int propagationRate;    // Συχνότητα ανταλλαγής πληροφορίας μεταξύ νησιών
    int propagationNumber;  // Πλήθος ατόμων που μεταναστεύουν
    QString propagationMethod; // Στρατηγική μετανάστευσης (π.χ. ring, random)
    int prop;               // Μετρητής για τον κύκλο διάδοσης (propagation)
    double localsearchRate; // Πιθανότητα εκτέλεσης τοπικής αναζήτησης
    int subPopEnable;       // Flag ενεργοποίησης δομής νησιών
    QString subPopEnableStr; // Αναπαράσταση του subPopEnable σε κείμενο
    QString termination;    // Κριτήριο τερματισμού (π.χ. max iterations, stagnation)

    // --- Βοηθητικά δεδομένα υποπληθυσμών ---
    std::vector<double> bestF2x;      // Καλύτερη θέση υποπληθυσμού 2
    std::vector<double> bestF2xOld;   // Προηγούμενη καλύτερη θέση υποπληθυσμού 2
    std::vector<std::vector<double>> bestSamply; // Αποθήκευση δειγμάτων για έλεγχο κατάστασης

    // --- Δομές κριτηρίων τερματισμού ανά νήμα ---
    std::vector<Similarity> threadSimilarity; // Έλεγχος ομοιότητας πληθυσμού
    std::vector<DoubleBox> threadDoublebox;   // Έλεγχος περιορισμού σε "κουτί" χώρου

    // --- ΒΟΗΘΗΤΙΚΕΣ ΜΕΘΟΔΟΙ ΝΗΣΙΩΝ ---
    bool checkSubCluster(int subCluster);            // Ελέγχει την κατάσταση ενός υποπληθυσμού
    void propagate();                                // Διαχειρίζεται τη μετακίνηση ατόμων μεταξύ νησιών
    void propagateBetween(int sender, int receiver); // Μεταφέρει δεδομένα μεταξύ δύο συγκεκριμένων νησιών
    void updateLeadersForSubpop(int k);              // Ενημερώνει τους "ηγέτες" ανά υποπληθυσμό
    double randomDouble(double min, double max);     // Παραγωγή τυχαίου double σε εύρος [min, max]

    // --- Παράμετροι PSO ---
    int nParticles;    // Συνολικός αριθμός σωματιδίων
    int dimension;     // Διαστάσεις του προβλήματος βελτιστοποίησης
    double w, c1, c2;  // Παράμετροι PSO: Αδράνεια (w), γνωστική (c1) και κοινωνική (c2) συνιστώσα
    int iter;          // Τρέχουσα επανάληψη
    int max_iterations;// Μέγιστος αριθμός επαναλήψεων

    // --- Δεδομένα Σμήνους  ---
    std::vector<std::vector<double>> x;      // Θέσεις σωματιδίων
    std::vector<std::vector<double>> v;      // Ταχύτητες σωματιδίων
    std::vector<std::vector<double>> pbest;  // Προσωπική καλύτερη θέση κάθε σωματιδίου
    std::vector<double> pbest_fitness;       // Fitness της προσωπικής καλύτερης θέσης
    std::vector<std::mt19937> cell_gen;      // Γεννήτριες τυχαίων αριθμών ανά νήμα (Mersenne Twister)

public:
    OPSO(); // Κατασκευαστής της κλάσης

    // --- Virtual μέθοδοι (Interface από τον Optimizer) ---
    virtual void init();                                         // Αρχικοποίηση πληθυσμού και μεταβλητών
    virtual void step();                                         // Εκτέλεση μίας επανάληψης του αλγορίθμου
    virtual double calculateInertia(int type, int current_iter, int max_iter); // Υπολογισμός δυναμικής αδράνειας
    virtual bool terminated ();                                  // Έλεγχος συνθηκών τερματισμού
    virtual void done();                                         // Ενέργειες μετά την ολοκλήρωση
    virtual void showDebug();                                    // Εκτύπωση πληροφοριών αποσφαλμάτωσης

    // --- Getters & Setters ---
    virtual void setFitness(int index, double f);                // Θέτει το fitness ενός σωματιδίου
    virtual double getFitness(int index) const;                  // Επιστρέφει το fitness ενός σωματιδίου
    virtual std::vector<double> getGenome(int index) const;      // Επιστρέφει τη θέση ενός σωματιδίου
    virtual double getBestFitness() const;                       // Επιστρέφει το καλύτερο παγκόσμιο fitness
    virtual std::vector<double> getBestPosition() const;         // Επιστρέφει τη θέση της καλύτερης λύσης

    virtual ~OPSO(); // Καταστροφέας της κλάσης
};

#endif
